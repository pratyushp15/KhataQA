"""Load a reader's cached outputs into SQLite plus a BM25 text index.

Sources:
  patram  data/patram_outputs  (Patram 1.5)
  ocr     data/ocr_baseline    (Tesseract + regex)
  truth   data/ground_truth    (upper bound, for sanity checks only)

Each record goes through arithmetic checks before it is trusted:
  taxable + cgst + sgst + igst == total   (within Rs 1)
  sum(item amounts) == taxable            (within Rs 1)
  cgst == sgst on intra-state invoices
A money field that fails a check is marked suspect, and the query engine
abstains rather than use it. This is how the system avoids silent errors.
"""
from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

from .common import GROUND_TRUTH, OCR_OUT, PATRAM_OUT, normalise_record, read_json

SOURCES = {"patram": PATRAM_OUT, "ocr": OCR_OUT, "truth": GROUND_TRUTH}
MONEY = ["taxable_value", "cgst", "sgst", "igst", "total"]
TOL = 1.0

SCHEMA = """
CREATE TABLE invoices (
  doc_id TEXT PRIMARY KEY, invoice_no TEXT, invoice_date TEXT, vendor_name TEXT,
  vendor_gstin TEXT, buyer_name TEXT, taxable_value REAL, cgst REAL, sgst REAL,
  igst REAL, total REAL, suspect TEXT, parsed_ok INTEGER
);
CREATE TABLE items (
  doc_id TEXT, description TEXT, hsn TEXT, qty REAL, rate REAL, amount REAL
);
"""


def validate(rec: dict) -> set[str]:
    """Return the set of money fields that cannot be trusted."""
    suspect = set()
    vals = {k: rec.get(k) for k in MONEY}
    item_amounts = [i.get("amount") for i in rec.get("items", [])]
    items_ok = None
    if vals["taxable_value"] is not None and item_amounts and all(a is not None for a in item_amounts):
        items_ok = abs(sum(item_amounts) - vals["taxable_value"]) <= TOL
        if not items_ok:
            suspect.update({"taxable_value", "items"})
    if all(v is not None for v in vals.values()):
        if abs(vals["taxable_value"] + vals["cgst"] + vals["sgst"] + vals["igst"] - vals["total"]) > TOL:
            # If the line items independently confirm the taxable value, blame the total only;
            # otherwise we can't tell which number is wrong, so distrust them all.
            suspect.update({"total"} if items_ok else set(MONEY))
    if vals["cgst"] and vals["sgst"] and abs(vals["cgst"] - vals["sgst"]) > TOL:
        suspect.update({"cgst", "sgst"})
    # A missing total can be recomputed only if every part is present and consistent;
    # we deliberately do NOT fill it in: an unreadable total stays unreadable.
    return suspect


def tokenize(text: str):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


class BM25:
    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.ids = list(docs)
        self.toks = [tokenize(docs[i]) for i in self.ids]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.toks)) / max(1, len(self.toks))
        df = Counter(t for toks in self.toks for t in set(toks))
        n = len(self.toks)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(toks) for toks in self.toks]

    def search(self, query: str, k: int = 5):
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            dl = len(self.toks[i])
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            if s > 0:
                scores.append((s, self.ids[i]))
        return [doc for _, doc in sorted(scores, reverse=True)[:k]]


class Index:
    def __init__(self, source: str, folder: Path | None = None):
        self.source = source
        folder = Path(folder or SOURCES[source])
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        texts = {}
        for path in sorted(folder.glob("*.json")):
            data = read_json(path)
            if source == "truth":
                rec, parsed_ok = normalise_record(data), True
                for f in data.get("occluded_fields", []):
                    rec[f] = None  # what a perfect reader could see on the page
                texts[data["doc_id"]] = " ".join(
                    [data["vendor_name"], data["invoice_no"]] + [i["description"] for i in data["items"]])
                doc_id = data["doc_id"]
            else:
                doc_id = data["doc_id"]
                rec = data.get("record") or normalise_record({})
                parsed_ok = bool(data.get("parsed_ok"))
                md = path.with_suffix(".md")
                texts[doc_id] = md.read_text(encoding="utf-8") if md.exists() else ""
            suspect = validate(rec) if source != "truth" else set()
            self.db.execute(
                "INSERT INTO invoices VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (doc_id, rec["invoice_no"], rec["invoice_date"], rec["vendor_name"], rec["vendor_gstin"],
                 rec["buyer_name"], rec["taxable_value"], rec["cgst"], rec["sgst"], rec["igst"], rec["total"],
                 ",".join(sorted(suspect)), int(parsed_ok)),
            )
            if "items" not in suspect:
                for it in rec["items"]:
                    self.db.execute("INSERT INTO items VALUES (?,?,?,?,?,?)",
                                    (doc_id, it["description"], it["hsn"], it["qty"], it["rate"], it["amount"]))
        self.db.commit()
        self.bm25 = BM25(texts)
        self.texts = texts

    def rows(self, sql: str, params=()):
        return [dict(r) for r in self.db.execute(sql, params)]

    def all_invoices(self):
        return self.rows("SELECT * FROM invoices")

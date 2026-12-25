"""Query tools over the index, with abstention, plus a rule-based router.

Every tool returns an Answer with the invoices it used (citations). A tool
abstains when a value it needs is unreadable or failed the arithmetic checks,
so the system says "I can't tell" instead of returning a wrong number.

The rule-based router handles the question templates in data/questions.jsonl
and keeps the evaluation fully reproducible with no API key. agent.py adds an
LLM router on top for free-form questions.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import asdict, dataclass, field

from .index import Index

MONTHS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
          "august": 8, "september": 9, "october": 10, "november": 11, "december": 12}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})


@dataclass
class Answer:
    answer: object = None
    abstain: bool = False
    reason: str = ""
    cited_docs: list = field(default_factory=list)
    tool: str = ""

    def to_dict(self):
        return asdict(self)


def norm(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def norm_invoice_no(s: str | None) -> str:
    s = norm(s)
    return s.replace("o", "0").replace("i", "1").replace("l", "1")


def similar(a: str | None, b: str | None) -> float:
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def month_of(iso: str | None):
    return int(iso[5:7]) if iso and len(iso) >= 7 else None


def bad(row: dict, fieldname: str) -> bool:
    return row.get(fieldname) is None or fieldname in (row.get("suspect") or "").split(",")


class Tools:
    def __init__(self, index: Index, vendor_threshold: float = 0.82):
        self.ix = index
        self.vendor_threshold = vendor_threshold

    # ---------- lookups ----------
    def _vendor_rows(self, vendor: str, month: int | None = None):
        rows = self.ix.all_invoices()
        if month:
            rows = [r for r in rows if month_of(r["invoice_date"]) == month or r["invoice_date"] is None]
        matched = [r for r in rows if similar(r["vendor_name"], vendor) >= self.vendor_threshold
                   and (month is None or month_of(r["invoice_date"]) == month)]
        unknown = [r for r in rows if r["vendor_name"] is None or r["invoice_date"] is None]
        return matched, unknown

    def find_invoice(self, invoice_no: str):
        target = norm_invoice_no(invoice_no)
        best, best_score = None, 0.0
        for r in self.ix.all_invoices():
            score = difflib.SequenceMatcher(None, norm_invoice_no(r["invoice_no"]), target).ratio()
            if score > best_score:
                best, best_score = r, score
        return best if best_score >= 0.9 else None

    # ---------- tools ----------
    def invoice_field(self, invoice_no: str, fieldname: str) -> Answer:
        r = self.find_invoice(invoice_no)
        if r is None:
            return Answer(abstain=True, reason=f"No invoice numbered {invoice_no} was found.", tool="invoice_field")
        if bad(r, fieldname):
            why = "failed the arithmetic check" if r.get(fieldname) is not None else "could not be read"
            return Answer(abstain=True, reason=f"The {fieldname.replace('_', ' ')} on {r['invoice_no']} {why}.",
                          cited_docs=[r["doc_id"]], tool="invoice_field")
        return Answer(answer=r[fieldname], cited_docs=[r["doc_id"]], tool="invoice_field")

    def vendor_sum(self, vendor: str, month: int | None, fields: list[str]) -> Answer:
        rows, unknown = self._vendor_rows(vendor, month)
        if unknown:
            return Answer(abstain=True, reason=f"{len(unknown)} invoice(s) have an unreadable vendor or date.",
                          cited_docs=[r["doc_id"] for r in unknown], tool="vendor_sum")
        if not rows:
            return Answer(answer=0.0, reason="No matching invoices.", tool="vendor_sum")
        blocked = [r for r in rows if any(bad(r, f) for f in fields)]
        if blocked:
            return Answer(abstain=True,
                          reason="Some amounts could not be trusted on " + ", ".join(r["invoice_no"] or r["doc_id"] for r in blocked) + ".",
                          cited_docs=[r["doc_id"] for r in rows], tool="vendor_sum")
        total = round(sum(sum(r[f] for f in fields) for r in rows), 2)
        return Answer(answer=total, cited_docs=[r["doc_id"] for r in rows], tool="vendor_sum")

    def vendor_count(self, vendor: str) -> Answer:
        rows, unknown = self._vendor_rows(vendor)
        unknown = [r for r in unknown if r["vendor_name"] is None]
        if unknown:
            return Answer(abstain=True, reason=f"{len(unknown)} invoice(s) have an unreadable vendor name.",
                          cited_docs=[r["doc_id"] for r in unknown], tool="vendor_count")
        return Answer(answer=len(rows), cited_docs=[r["doc_id"] for r in rows], tool="vendor_count")

    def vendor_gstin(self, vendor: str) -> Answer:
        rows, _ = self._vendor_rows(vendor)
        values = [r["vendor_gstin"] for r in rows if r["vendor_gstin"]]
        if not values:
            return Answer(abstain=True, reason="No readable GSTIN for that vendor.", tool="vendor_gstin")
        top = max(set(values), key=values.count)  # majority vote across that vendor's invoices
        return Answer(answer=top, cited_docs=[r["doc_id"] for r in rows if r["vendor_gstin"] == top], tool="vendor_gstin")

    def item_lookup(self, item: str) -> Answer:
        hits = {}
        for row in self.ix.rows("SELECT doc_id, description FROM items"):
            if similar(row["description"], item) >= 0.85 or norm(item) in norm(row["description"]):
                hits[row["doc_id"]] = True
        if not hits:  # fall back to free-text search over the transcriptions
            for doc in self.ix.bm25.search(item, k=10):
                if norm(item) in norm(self.ix.texts.get(doc, "")):
                    hits[doc] = True
        docs = sorted(hits)
        nos = []
        for d in docs:
            r = self.ix.rows("SELECT invoice_no FROM invoices WHERE doc_id=?", (d,))
            nos.append(r[0]["invoice_no"] if r and r[0]["invoice_no"] else d)
        return Answer(answer=sorted(nos), cited_docs=docs, tool="item_lookup")

    def hsn_spend(self, hsn: str) -> Answer:
        rows = self.ix.rows("SELECT doc_id, amount FROM items WHERE hsn=?", (hsn,))
        if any(r["amount"] is None for r in rows):
            return Answer(abstain=True, reason="A line amount for that HSN could not be read.",
                          cited_docs=sorted({r["doc_id"] for r in rows}), tool="hsn_spend")
        # Only invoices whose line items failed the check AND whose text mentions this HSN can change the sum
        suspect_docs = [r["doc_id"] for r in self.ix.all_invoices()
                        if "items" in (r["suspect"] or "") and hsn in self.ix.texts.get(r["doc_id"], "")]
        if suspect_docs:
            return Answer(abstain=True, reason=f"Line items on {len(suspect_docs)} invoice(s) failed the check.",
                          cited_docs=suspect_docs, tool="hsn_spend")
        return Answer(answer=round(sum(r["amount"] for r in rows), 2),
                      cited_docs=sorted({r["doc_id"] for r in rows}), tool="hsn_spend")

    def largest_in_month(self, month: int) -> Answer:
        rows = [r for r in self.ix.all_invoices() if month_of(r["invoice_date"]) == month]
        undated = [r for r in self.ix.all_invoices() if r["invoice_date"] is None]
        if undated or any(bad(r, "taxable_value") for r in rows):
            return Answer(abstain=True, reason="Some invoices that month have an unreadable date or taxable value.",
                          tool="largest_in_month")
        if not rows:
            return Answer(abstain=True, reason="No invoices found that month.", tool="largest_in_month")
        best = max(rows, key=lambda r: r["taxable_value"])
        return Answer(answer=best["invoice_no"], cited_docs=[best["doc_id"]], tool="largest_in_month")

    def igst_vendors(self) -> Answer:
        rows = self.ix.all_invoices()
        hit = [r for r in rows if r["igst"] and r["igst"] > 0]
        return Answer(answer=sorted({r["vendor_name"] for r in hit if r["vendor_name"]}),
                      cited_docs=[r["doc_id"] for r in hit], tool="igst_vendors")


# ---------------- rule-based router ----------------
PATTERNS = [
    (r"grand total of invoice (?P<no>\S+?)\??$", lambda t, m: t.invoice_field(m["no"], "total")),
    (r"what date was invoice (?P<no>\S+?) issued", lambda t, m: t.invoice_field(m["no"], "invoice_date")),
    (r"how much gst did we pay to (?P<v>.+?) in (?P<m>[a-z]+)",
     lambda t, m: t.vendor_sum(m["v"], MONTHS[m["m"]], ["cgst", "sgst", "igst"])),
    (r"spend in total, including tax, with (?P<v>.+?) in (?P<m>[a-z]+)",
     lambda t, m: t.vendor_sum(m["v"], MONTHS[m["m"]], ["total"])),
    (r"how many invoices did (?P<v>.+?) send", lambda t, m: t.vendor_count(m["v"])),
    (r"gstin of (?P<v>.+?)\??$", lambda t, m: t.vendor_gstin(m["v"])),
    (r"which invoices include (?P<i>.+?)\??$", lambda t, m: t.item_lookup(m["i"])),
    (r"hsn(?: code)? (?P<h>\d{4})", lambda t, m: t.hsn_spend(m["h"])),
    (r"highest taxable value in (?P<m>[a-z]+)", lambda t, m: t.largest_in_month(MONTHS[m["m"]])),
    (r"which vendors charged igst", lambda t, m: t.igst_vendors()),
]


def route_rules(tools: Tools, question: str) -> Answer | None:
    q = question.strip()
    for pat, fn in PATTERNS:
        m = re.search(pat, q, re.I)
        if m:
            groups = {k: (v.lower() if k == "m" else v) for k, v in m.groupdict().items()}
            return fn(tools, groups)
    return None

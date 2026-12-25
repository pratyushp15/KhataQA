"""Shared paths, field schema and helpers for KhataQA."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(os.environ.get("KHATAQA_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
INVOICES = DATA / "invoices"
GROUND_TRUTH = DATA / "ground_truth"
PATRAM_OUT = DATA / "patram_outputs"
OCR_OUT = DATA / "ocr_baseline"
QUESTIONS = DATA / "questions.jsonl"
DB_DIR = DATA / "index"

# Fields every reader must produce for each invoice. A value of None means
# "could not read" and drives abstention downstream.
FIELDS = [
    "invoice_no",
    "invoice_date",  # YYYY-MM-DD
    "vendor_name",
    "vendor_gstin",
    "buyer_name",
    "taxable_value",
    "cgst",
    "sgst",
    "igst",
    "total",
]
ITEM_FIELDS = ["description", "hsn", "qty", "rate", "amount"]

UNCLEAR_MARKERS = {"", "unclear", "null", "none", "n/a", "na", "i don't know", "unknown", "-"}


def read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def to_number(value):
    """Parse '1,23,456.50', 'Rs. 450', '₹ 12.5' -> float. None if unreadable."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if s.lower() in UNCLEAR_MARKERS:
        return None
    s = re.sub(r"(?i)rs\.?|inr|₹", "", s)
    s = s.replace(",", "").strip()
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


def clean_text(value):
    if value is None:
        return None
    s = str(value).strip()
    return None if s.lower() in UNCLEAR_MARKERS else s


MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}


def to_iso_date(value):
    """Accept 2026-11-03, 03/11/2026, 03-11-2026, 3 Nov 2026 -> '2026-11-03'."""
    s = clean_text(value)
    if not s:
        return None
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        y, mo, d = m.groups()
        return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"
    m = re.search(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", s)
    if m:
        d, mo, y = m.groups()  # Indian invoices use DD/MM/YYYY
        return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"
    m = re.search(r"(\d{1,2})\s+([A-Za-z]{3})[A-Za-z]*\.?,?\s+(\d{4})", s)
    if m and m.group(2).lower() in MONTHS:
        d, mon, y = m.groups()
        return f"{int(y):04d}-{MONTHS[mon.lower()]:02d}-{int(d):02d}"
    return None


def normalise_record(raw: dict) -> dict:
    """Coerce a reader's raw JSON into the common schema."""
    rec = {}
    for k in FIELDS:
        v = raw.get(k)
        if k in {"taxable_value", "cgst", "sgst", "igst", "total"}:
            rec[k] = to_number(v)
        elif k == "invoice_date":
            rec[k] = to_iso_date(v)
        else:
            rec[k] = clean_text(v)
    items = []
    for it in raw.get("items") or []:
        if not isinstance(it, dict):
            continue
        items.append(
            {
                "description": clean_text(it.get("description")),
                "hsn": clean_text(it.get("hsn")),
                "qty": to_number(it.get("qty")),
                "rate": to_number(it.get("rate")),
                "amount": to_number(it.get("amount")),
            }
        )
    rec["items"] = items
    return rec


def extract_json_block(text: str):
    """Pull the first JSON object out of a model reply (handles ```json fences)."""
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidate = fence.group(1) if fence else None
    if candidate is None:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            return None
        candidate = text[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        # Common small-model slips: trailing commas, single quotes
        fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            return None

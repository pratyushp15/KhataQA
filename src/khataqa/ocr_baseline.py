"""Baseline reader: Tesseract OCR text + regular-expression field extraction.

This is the "classic" pipeline Patram is compared against. It produces the
same files as read_patram.py, in data/ocr_baseline/.
Needs the tesseract binary (apt install tesseract-ocr, or the Windows installer).
Run:  python -m khataqa.ocr_baseline
"""
from __future__ import annotations

import argparse
import re
import subprocess
import time
from pathlib import Path

from .common import INVOICES, OCR_OUT, normalise_record, write_json

GSTIN_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]\b")
AMOUNT = r"([\d,]+\.\d{2})"


def ocr(path: Path) -> str:
    res = subprocess.run(["tesseract", str(path), "stdout", "--psm", "4"],
                         capture_output=True, text=True, check=True)
    return res.stdout


def find(pattern: str, text: str, flags=re.I):
    m = re.search(pattern, text, flags)
    return m.group(1).strip() if m else None


def parse_items(text: str):
    items = []
    # S.No  Description  HSN  Qty  Rate  Amount
    row = re.compile(r"^\s*(?:\d+\s+)?(.+?)\s+(\d{4})\s+(\d+)\s+" + AMOUNT + r"\s+" + AMOUNT + r"\s*$")
    for line in text.splitlines():
        m = row.match(line)
        if m:
            desc, hsn, qty, rate, amount = m.groups()
            items.append({"description": desc, "hsn": hsn, "qty": qty, "rate": rate, "amount": amount})
    return items


# Generic label synonyms seen on Indian GST invoices (a fair, non-template baseline)
L_NO = r"(?:Invoice\s*No|Bill\s*No|Invoice\s*#|Inv\.?\s*No)[:.#]?\s*([A-Z0-9/\-]+)"
L_DATE = r"(?:Invoice\s*Date|Dated|Date)[:.]?\s*([0-9]{1,2}[/ .-][A-Za-z0-9]{2,3}[/ .-][0-9]{4})"
L_BILL = r"(?:Bill\s*To|Buyer|Customer)[:.]?\s*([^,\n]+)"
L_TAXABLE = r"(?:Taxable\s*Value|Total\s*Before\s*Tax|Sub\s*Total)\s*" + AMOUNT
L_CGST = r"(?:CGST|Central\s*Tax)\s*@?\s*" + AMOUNT
L_SGST = r"(?:SGST|State\s*Tax)\s*@?\s*" + AMOUNT
L_IGST = r"(?:IGST|Integrated\s*Tax)\s*@?\s*" + AMOUNT
L_TOTAL = r"(?:Grand\s*Total|Total\s*Amount\s*Payable|Net\s*Amount)[^\d\n]*" + AMOUNT


def extract_fields(text: str) -> dict:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    vendor = lines[0].title() if lines else None
    gstin = GSTIN_RE.search(text.replace(" ", ""))
    has_igst = re.search(r"\b(?:IGST|Integrated\s*Tax)\b", text) is not None
    return {
        "invoice_no": find(L_NO, text),
        "invoice_date": find(L_DATE, text),
        "vendor_name": vendor,
        "vendor_gstin": gstin.group(0) if gstin else None,
        "buyer_name": find(L_BILL, text),
        "taxable_value": find(L_TAXABLE, text),
        "cgst": "0" if has_igst else find(L_CGST, text),
        "sgst": "0" if has_igst else find(L_SGST, text),
        "igst": find(L_IGST, text) if has_igst else "0",
        "total": find(L_TOTAL, text),
        "items": parse_items(text),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(INVOICES))
    ap.add_argument("--out", default=str(OCR_OUT))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for page in sorted(Path(args.images).glob("*.png")):
        t0 = time.perf_counter()
        text = ocr(page)
        dt = time.perf_counter() - t0
        raw = extract_fields(text)
        write_json(out_dir / f"{page.stem}.json", {
            "doc_id": page.stem, "model": "tesseract+regex", "raw_extract": text,
            "parsed_ok": True, "record": normalise_record(raw), "latency_s": {"extract": round(dt, 2)},
        })
        (out_dir / f"{page.stem}.md").write_text(text, encoding="utf-8")
        print(f"{page.stem}: {dt:.1f}s")


if __name__ == "__main__":
    main()

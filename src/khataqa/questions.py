"""Build a labelled question set from the ground truth.

Each question has a gold answer, the gold invoices that support it, and
`expect_abstain` when a careful system should refuse (the needed value is
smudged on the page).
Run:  python -m khataqa.questions --seed 11
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import date

from .common import GROUND_TRUTH, QUESTIONS, read_json

MONTH_NAMES = {10: "October", 11: "November", 12: "December"}


def load_truth():
    return [read_json(p) for p in sorted(GROUND_TRUTH.glob("*.json"))]


def q(qid, qtype, text, answer, docs, abstain=False, answer_type="number"):
    return {
        "id": qid,
        "type": qtype,
        "question": text,
        "answer": answer,
        "answer_type": answer_type,
        "gold_docs": sorted(docs),
        "expect_abstain": abstain,
    }


def build(truth, rng: random.Random):
    out = []
    by_vendor_month = defaultdict(list)
    by_vendor = defaultdict(list)
    by_month = defaultdict(list)
    for t in truth:
        m = date.fromisoformat(t["invoice_date"]).month
        by_vendor_month[(t["vendor_name"], m)].append(t)
        by_vendor[t["vendor_name"]].append(t)
        by_month[m].append(t)

    def nid():
        return f"q{len(out) + 1:03d}"

    # 1. Grand total of one invoice (includes every smudged invoice -> abstain)
    smudged = [t for t in truth if "total" in t["occluded_fields"]]
    clean = [t for t in truth if "total" not in t["occluded_fields"]]
    for t in smudged + rng.sample(clean, 5):
        out.append(q(nid(), "invoice_total", f"What is the grand total of invoice {t['invoice_no']}?",
                     None if t in smudged else t["total"], [t["doc_id"]], abstain=t in smudged))

    # 2. GST paid to a vendor in a month
    combos = sorted(by_vendor_month)
    for vendor, m in rng.sample(combos, min(7, len(combos))):
        docs = by_vendor_month[(vendor, m)]
        gst = round(sum(d["cgst"] + d["sgst"] + d["igst"] for d in docs), 2)
        out.append(q(nid(), "vendor_gst_month", f"How much GST did we pay to {vendor} in {MONTH_NAMES[m]} 2026?",
                     gst, [d["doc_id"] for d in docs]))

    # 3. Invoice count per vendor
    for vendor in rng.sample(sorted(by_vendor), 5):
        docs = by_vendor[vendor]
        out.append(q(nid(), "vendor_count", f"How many invoices did {vendor} send us between October and December 2026?",
                     len(docs), [d["doc_id"] for d in docs]))

    # 4. Which invoices include an item
    items = defaultdict(set)
    for t in truth:
        for it in t["items"]:
            items[it["description"]].add(t["invoice_no"])
    item_docs = {name: [t["doc_id"] for t in truth if any(i["description"] == name for i in t["items"])] for name in items}
    for name in rng.sample(sorted(items), 7):
        out.append(q(nid(), "item_lookup", f"Which invoices include {name}?", sorted(items[name]),
                     item_docs[name], answer_type="list"))

    # 5. GSTIN of a vendor
    for vendor in rng.sample(sorted(by_vendor), 5):
        d0 = by_vendor[vendor][0]
        out.append(q(nid(), "vendor_gstin", f"What is the GSTIN of {vendor}?", d0["vendor_gstin"],
                     [d["doc_id"] for d in by_vendor[vendor]], answer_type="string"))

    # 6. Highest taxable value in a month
    for m in sorted(by_month):
        best = max(by_month[m], key=lambda d: d["taxable_value"])
        out.append(q(nid(), "largest_in_month", f"Which invoice had the highest taxable value in {MONTH_NAMES[m]} 2026?",
                     best["invoice_no"], [best["doc_id"]], answer_type="string"))

    # 7. Spend by HSN code
    hsn_amount = defaultdict(float)
    hsn_docs = defaultdict(set)
    for t in truth:
        for it in t["items"]:
            hsn_amount[it["hsn"]] += it["amount"]
            hsn_docs[it["hsn"]].add(t["doc_id"])
    for hsn in rng.sample(sorted(hsn_amount), 6):
        out.append(q(nid(), "hsn_spend", f"What was the total taxable amount spent on HSN code {hsn}?",
                     round(hsn_amount[hsn], 2), hsn_docs[hsn]))

    # 8. Total spend incl. tax with a vendor in a month (abstain if a total is smudged)
    for vendor, m in rng.sample(combos, min(6, len(combos))):
        docs = by_vendor_month[(vendor, m)]
        blocked = any("total" in d["occluded_fields"] for d in docs)
        out.append(q(nid(), "vendor_spend_month",
                     f"How much did we spend in total, including tax, with {vendor} in {MONTH_NAMES[m]} 2026?",
                     None if blocked else round(sum(d["total"] for d in docs), 2), [d["doc_id"] for d in docs],
                     abstain=blocked))

    # 9. Which vendors charged IGST (inter-state)
    igst_vendors = sorted({t["vendor_name"] for t in truth if t["igst"] > 0})
    out.append(q(nid(), "igst_vendors", "Which vendors charged IGST?", igst_vendors,
                 [t["doc_id"] for t in truth if t["igst"] > 0], answer_type="list"))

    # 10. Date of an invoice
    for t in rng.sample(truth, 4):
        out.append(q(nid(), "invoice_date", f"On what date was invoice {t['invoice_no']} issued?",
                     t["invoice_date"], [t["doc_id"]], answer_type="date"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    qs = build(load_truth(), random.Random(args.seed))
    with open(QUESTIONS, "w", encoding="utf-8") as f:
        for item in qs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    n_abs = sum(x["expect_abstain"] for x in qs)
    print(f"Wrote {len(qs)} questions ({n_abs} expect abstain) to {QUESTIONS}")


if __name__ == "__main__":
    main()

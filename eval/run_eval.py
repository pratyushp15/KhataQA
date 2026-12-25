"""One command: score every reader on the labelled questions and print a table.

  python eval/run_eval.py                       # patram vs ocr baseline
  python eval/run_eval.py --sources truth,ocr   # sanity check without Patram outputs
  python eval/run_eval.py --json results.json   # also save full per-question results

Metrics
  accuracy          share of all questions answered correctly (a correct
                    abstention on a smudged value counts as correct)
  silent errors     share of questions answered with a WRONG value (the
                    number we most want at zero)
  abstained         share of answerable questions where the system said
                    it couldn't tell
  abstain recall    of the questions that SHOULD be refused, how many were
  citation match    of correct answers, how many cited exactly the gold invoices
  field accuracy    per-field reading accuracy against ground truth
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from khataqa.common import FIELDS, GROUND_TRUTH, QUESTIONS, read_json  # noqa: E402
from khataqa.engine import Tools, norm, route_rules  # noqa: E402
from khataqa.index import SOURCES, Index  # noqa: E402

TOL = 1.0
NAME_FIELDS = {"vendor_name", "buyer_name"}


def same(pred, gold, kind) -> bool:
    if pred is None:
        return False
    if kind == "number":
        try:
            return abs(float(pred) - float(gold)) <= TOL
        except (TypeError, ValueError):
            return False
    if kind == "list":
        return sorted(norm(x) for x in pred) == sorted(norm(x) for x in gold)
    return norm(str(pred)) == norm(str(gold))


def field_accuracy(folder: Path):
    hits, totals = defaultdict(int), defaultdict(int)
    for gt_path in sorted(GROUND_TRUTH.glob("*.json")):
        gt = read_json(gt_path)
        p = folder / gt_path.name
        rec = (read_json(p).get("record") or {}) if p.exists() else {}
        for f in FIELDS:
            if f == "total" and "total" in gt["occluded_fields"]:
                continue  # unreadable by design
            totals[f] += 1
            kind = "number" if f in {"taxable_value", "cgst", "sgst", "igst", "total"} else "string"
            pred, gold = rec.get(f), gt[f]
            if f in NAME_FIELDS and pred:
                # The page prints "Name, City"; the ground truth stores the name only.
                pred = str(pred).split(",")[0]
            hits[f] += same(pred, gold, kind)
    return {f: hits[f] / totals[f] for f in FIELDS if totals[f]}


def latency(folder: Path):
    vals = []
    for p in folder.glob("*.json"):
        lat = read_json(p).get("latency_s") or {}
        if lat:
            vals.append(sum(lat.values()))
    return statistics.median(vals) if vals else None


def evaluate(source: str, folder: Path, questions):
    ix = Index(source, folder)
    tools = Tools(ix)
    rows = []
    for q in questions:
        ans = route_rules(tools, q["question"])
        if ans is None:
            outcome = "unrouted"
        elif q["expect_abstain"]:
            outcome = "correct" if ans.abstain else "wrong"
        elif ans.abstain:
            outcome = "abstained"
        else:
            outcome = "correct" if same(ans.answer, q["answer"], q["answer_type"]) else "wrong"
        cite_ok = bool(ans) and outcome == "correct" and not q["expect_abstain"] and \
            sorted(ans.cited_docs) == sorted(q["gold_docs"])
        rows.append({"id": q["id"], "type": q["type"], "question": q["question"], "gold": q["answer"],
                     "pred": None if ans is None else ans.answer,
                     "abstain": None if ans is None else ans.abstain,
                     "reason": None if ans is None else ans.reason,
                     "cited": None if ans is None else ans.cited_docs,
                     "outcome": outcome, "citation_ok": cite_ok})
    n = len(rows)
    answerable = [r for r, q in zip(rows, questions) if not q["expect_abstain"]]
    should_abstain = [r for r, q in zip(rows, questions) if q["expect_abstain"]]
    correct_answers = [r for r in answerable if r["outcome"] == "correct"]
    summary = {
        "source": source,
        "questions": n,
        "accuracy": sum(r["outcome"] == "correct" for r in rows) / n,
        "silent_errors": sum(r["outcome"] == "wrong" for r in rows) / n,
        "abstained": sum(r["outcome"] == "abstained" for r in answerable) / max(1, len(answerable)),
        "abstain_recall": sum(r["outcome"] == "correct" for r in should_abstain) / max(1, len(should_abstain)),
        "citation_match": sum(r["citation_ok"] for r in correct_answers) / max(1, len(correct_answers)),
        "field_accuracy": field_accuracy(folder) if source != "truth" else None,
        "median_latency_s": latency(folder) if source != "truth" else None,
    }
    by_type = defaultdict(lambda: [0, 0])
    for r in rows:
        by_type[r["type"]][0] += r["outcome"] == "correct"
        by_type[r["type"]][1] += 1
    summary["by_type"] = {k: f"{a}/{b}" for k, (a, b) in sorted(by_type.items())}
    return summary, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="patram,ocr")
    ap.add_argument("--patram-dir", default=None, help="override folder for Patram outputs")
    ap.add_argument("--json", default=None, help="save per-question results here")
    args = ap.parse_args()

    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    results, details = [], {}
    for source in [s.strip() for s in args.sources.split(",") if s.strip()]:
        folder = Path(args.patram_dir) if (source == "patram" and args.patram_dir) else SOURCES[source]
        if not any(folder.glob("*.json")):
            print(f"[skip] no outputs for '{source}' in {folder}. Run the reader first.")
            continue
        summary, rows = evaluate(source, folder, questions)
        results.append(summary)
        details[source] = rows

    if not results:
        sys.exit(1)
    print(f"\nKhataQA evaluation: {len(questions)} questions over {len(list(GROUND_TRUTH.glob('*.json')))} invoices\n")
    cols = ["accuracy", "silent_errors", "abstained", "abstain_recall", "citation_match"]
    print(f"{'system':<10}" + "".join(f"{c:>16}" for c in cols) + f"{'median s/page':>16}")
    for s in results:
        lat = f"{s['median_latency_s']:.2f}" if s["median_latency_s"] is not None else "-"
        print(f"{s['source']:<10}" + "".join(f"{s[c] * 100:>15.1f}%" for c in cols) + f"{lat:>16}")
    print("\nCorrect answers by question type")
    types = sorted({t for s in results for t in s["by_type"]})
    print(f"{'type':<22}" + "".join(f"{s['source']:>10}" for s in results))
    for t in types:
        print(f"{t:<22}" + "".join(f"{s['by_type'].get(t, '-'):>10}" for s in results))
    fa = [s for s in results if s["field_accuracy"]]
    if fa:
        print("\nField reading accuracy against ground truth")
        print(f"{'field':<16}" + "".join(f"{s['source']:>10}" for s in fa))
        for f in FIELDS:
            print(f"{f:<16}" + "".join(f"{s['field_accuracy'][f] * 100:>9.1f}%" for s in fa))
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": results, "details": details}, indent=2), encoding="utf-8")
        print(f"\nSaved per-question results to {args.json}")


if __name__ == "__main__":
    main()

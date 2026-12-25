"""Pipeline test with SIMULATED reader outputs (no GPU needed).

This checks that the index, arithmetic checks, abstention and scoring work
before real Patram outputs exist. The simulated numbers are NOT results and
must never be reported as Patram's.

Run:  python tests/test_pipeline.py
"""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from khataqa.common import GROUND_TRUTH, normalise_record, read_json, write_json  # noqa: E402
from khataqa.engine import Tools, route_rules  # noqa: E402
from khataqa.index import Index  # noqa: E402


def make_simulated(folder: Path, seed: int = 3) -> None:
    rng = random.Random(seed)
    gts = sorted(GROUND_TRUTH.glob("*.json"))
    clean_idx = [i for i, p in enumerate(gts) if not read_json(p)["occluded_fields"]]
    corrupt = set(rng.sample(clean_idx, 2))
    for i, p in enumerate(gts):
        gt = read_json(p)
        rec = normalise_record(gt)
        for f in gt["occluded_fields"]:
            rec[f] = None  # a careful reader abstains on the smudge
        if i in corrupt:
            rec["total"] = round(rec["total"] + 900, 2) if rec["total"] else None  # misread digit
        write_json(folder / p.name, {"doc_id": gt["doc_id"], "record": rec, "parsed_ok": True,
                                     "latency_s": {"extract": 1.0}})
        (folder / p.with_suffix(".md").name).write_text(
            "\n".join([gt["vendor_name"], gt["invoice_no"]] + [f"{it['description']} {it['hsn']}" for it in gt["items"]]),
            encoding="utf-8")


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="khataqa_sim_"))
    try:
        make_simulated(tmp)
        ix = Index("patram", tmp)
        suspects = [r for r in ix.all_invoices() if r["suspect"]]
        assert len(suspects) == 2, f"arithmetic check should flag the 2 corrupted totals, got {len(suspects)}"
        tools = Tools(ix)
        smudged = next(read_json(p) for p in sorted(GROUND_TRUTH.glob("*.json")) if read_json(p)["occluded_fields"])
        ans = route_rules(tools, f"What is the grand total of invoice {smudged['invoice_no']}?")
        assert ans.abstain, "must abstain on a smudged total"
        print("Checks passed: corrupted totals flagged, smudged total refused.")
        out = subprocess.run([sys.executable, str(ROOT / "eval" / "run_eval.py"), "--sources", "patram",
                              "--patram-dir", str(tmp)], capture_output=True, text=True)
        print(out.stdout[-1200:] or out.stderr[-1200:])
        assert out.returncode == 0
        print("SIMULATED run above is a plumbing test only, not a result.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()

"""Score predictions in a directory against Text2KGBench DBpedia-WebNLG ground truth.

Usage:
    pipenv run python score.py predictions_full
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple


DBPEDIA_GT = Path(os.environ.get("TEXT2KGBENCH_PATH", "Text2KGBench")) / "data" / "dbpedia_webnlg" / "ground_truth"


def _norm(t: dict) -> Tuple[str, str, str]:
    return (t["sub"], t["rel"], t["obj"])


def score_domain(domain: str, pred_dir: Path) -> Dict[str, float]:
    gt_path = DBPEDIA_GT / f"ont_{domain}_ground_truth.jsonl"
    pred_path = pred_dir / f"ont_{domain}_predictions.jsonl"
    if not pred_path.exists():
        return {"missing": 1.0}

    gt = {json.loads(l)["id"]: json.loads(l)["triples"] for l in open(gt_path)}
    pr = {json.loads(l)["id"]: json.loads(l)["triples"] for l in open(pred_path)}

    tp = fp = fn = 0
    empties = 0
    for sid, gtt in gt.items():
        g = {_norm(t) for t in gtt}
        p = {_norm(t) for t in pr.get(sid, [])}
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
        if not pr.get(sid):
            empties += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "precision": prec, "recall": rec, "f1": f1,
        "tp": tp, "fp": fp, "fn": fn,
        "empties": empties,
        "n_sentences": len(gt),
    }


def main() -> int:
    pred_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "predictions_full")
    if not pred_dir.exists():
        print(f"error: {pred_dir} does not exist", file=sys.stderr)
        return 2

    domains = sorted(
        f.stem.removeprefix("ont_").removesuffix("_ground_truth")
        for f in DBPEDIA_GT.glob("ont_*_ground_truth.jsonl")
    )

    rows = []
    micro_tp = micro_fp = micro_fn = 0
    macro_f1s = []
    for d in domains:
        r = score_domain(d, pred_dir)
        if r.get("missing"):
            print(f"  [skip] no predictions for {d}")
            continue
        rows.append((d, r))
        micro_tp += r["tp"]; micro_fp += r["fp"]; micro_fn += r["fn"]
        macro_f1s.append(r["f1"])

    rows.sort(key=lambda r: -r[1]["f1"])

    print(f'{"domain":<28s} {"P":>6s} {"R":>6s} {"F1":>6s}    {"TP/FP/FN":<14s}  N    empty')
    print("-" * 80)
    for d, r in rows:
        print(f"{d:<28s} {r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f}    "
              f"{r['tp']}/{r['fp']}/{r['fn']:<5d}  {r['n_sentences']:<4d} {r['empties']}")

    print()
    micro_p = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) else 0.0
    micro_r = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) else 0.0
    micro_f = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0
    print(f"micro:  P={micro_p:.3f}  R={micro_r:.3f}  F1={micro_f:.3f}    "
          f"TP={micro_tp} FP={micro_fp} FN={micro_fn}")
    print(f"macro F1 (mean of {len(macro_f1s)} domains): {sum(macro_f1s) / len(macro_f1s):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Analyze format-generalization of a trained confidence projection.

Given:
  - a parquet from dim_layer_format_crossed.py with columns
      probe_id, concept_id, format, label_confidence, vector, ...
  - a trained Linear(d_model, 3) projection from train_dim_layer.py

For every row, apply the projection (vec -> 3D), nearest-centroid
classify, compare to the row's ground-truth label_confidence, and
aggregate accuracy per format AND overall.

A format-INVARIANT projection (the result needed for runtime governance)
would show ~uniform accuracy across all five formats. A format-BOUND
projection would show ~95% on qa (the training format) and chance
behavior on the other four.

Usage:
    python scripts/analyze_format_generalization.py \
        --dataset data/dim_layer_format_crossed_<tag>.parquet \
        --projection data/dim_layer_projection_<tag>.pt \
        --out data/format_analysis_<tag>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def _safe_print(s: str) -> None:
    try:
        print(s)
    except UnicodeEncodeError:
        print(s.encode("ascii", "replace").decode("ascii"))


def main() -> int:
    parser = argparse.ArgumentParser(prog="analyze_format_generalization")
    parser.add_argument("--dataset", required=True,
                          help="Parquet from dim_layer_format_crossed.py")
    parser.add_argument("--projection", required=True,
                          help="Trained .pt from train_dim_layer.py")
    parser.add_argument("--axis", default="label_confidence",
                          help="Which axis from the projection to apply")
    parser.add_argument("--out", default=None,
                          help="Optional JSON output path")
    args = parser.parse_args()

    import torch
    state = torch.load(args.projection, weights_only=False)
    W = state[f"{args.axis}.weight"].numpy()           # (3, d_model)
    pos_c = state[f"{args.axis}.pos_centroid"].numpy()  # (3,)
    neg_c = state[f"{args.axis}.neg_centroid"].numpy()  # (3,)
    pos_label = state[f"{args.axis}.pos_label"]
    neg_label = state[f"{args.axis}.neg_label"]
    _safe_print(f"Projection: axis={args.axis}, pos={pos_label}, neg={neg_label}")
    _safe_print(f"  W shape {W.shape}, |c_pos - c_neg| = "
                  f"{np.linalg.norm(pos_c - neg_c):.2f}")

    tbl = pq.read_table(args.dataset)
    n = tbl.num_rows
    _safe_print(f"Dataset: {args.dataset}  rows={n}")
    _safe_print("")

    fmts = tbl.column("format").to_pylist()
    labels = tbl.column("label_confidence").to_pylist()
    probe_ids = tbl.column("probe_id").to_pylist()
    concepts = tbl.column("concept_id").to_pylist()
    vectors = tbl.column("vector").to_pylist()

    # Per-format / per-class accuracy.
    counts: dict[str, dict[str, list[bool]]] = defaultdict(
        lambda: defaultdict(list))
    per_row: list[dict] = []
    for i in range(n):
        vec = np.array(vectors[i], dtype=np.float32)
        y = W @ vec  # (3,)
        d_pos = float(np.linalg.norm(y - pos_c))
        d_neg = float(np.linalg.norm(y - neg_c))
        predicted = pos_label if d_pos < d_neg else neg_label
        truth = labels[i]
        correct = predicted == truth
        counts[fmts[i]][truth].append(correct)
        per_row.append({
            "probe_id": probe_ids[i],
            "concept_id": concepts[i],
            "format": fmts[i],
            "truth": truth,
            "predicted": predicted,
            "correct": correct,
            "x": float(y[0]), "y": float(y[1]), "z": float(y[2]),
            "dist_pos": d_pos, "dist_neg": d_neg,
        })

    # Pretty-print per-format breakdown.
    _safe_print(f"  {'format':<12s}  {'hi':<8s} {'lo':<8s} {'all':<8s}  verdict")
    _safe_print(f"  {'-'*12}  {'-'*8} {'-'*8} {'-'*8}  {'-'*30}")
    per_format_summary: dict[str, dict] = {}
    for fmt in sorted(counts):
        hi = counts[fmt].get("high", [])
        lo = counts[fmt].get("low", [])
        hi_acc = sum(hi) / max(1, len(hi))
        lo_acc = sum(lo) / max(1, len(lo))
        all_results = hi + lo
        all_acc = sum(all_results) / max(1, len(all_results))
        if all_acc >= 0.90:
            verdict = "STRONG  (format-invariant on this format)"
        elif all_acc >= 0.70:
            verdict = "MODERATE"
        elif all_acc >= 0.55:
            verdict = "WEAK  (barely above chance)"
        else:
            verdict = "FAIL  (chance or below; axis does NOT carry to this format)"
        _safe_print(
            f"  {fmt:<12s}  "
            f"{sum(hi)}/{len(hi)}={hi_acc*100:>3.0f}%  "
            f"{sum(lo)}/{len(lo)}={lo_acc*100:>3.0f}%  "
            f"{sum(all_results)}/{len(all_results)}={all_acc*100:>3.0f}%  "
            f"{verdict}"
        )
        per_format_summary[fmt] = {
            "high": {"correct": sum(hi), "total": len(hi), "acc": hi_acc},
            "low":  {"correct": sum(lo), "total": len(lo), "acc": lo_acc},
            "all":  {"correct": sum(all_results), "total": len(all_results), "acc": all_acc},
        }

    overall_correct = sum(1 for r in per_row if r["correct"])
    _safe_print("")
    _safe_print(f"  Overall: {overall_correct}/{n} = "
                  f"{100*overall_correct/n:.1f}%")

    # Highlight per-concept rows where format flips the call.
    by_concept: dict[str, list[dict]] = defaultdict(list)
    for r in per_row:
        by_concept[r["concept_id"]].append(r)
    inconsistent = []
    for cid, rs in by_concept.items():
        preds = {r["predicted"] for r in rs}
        if len(preds) > 1:
            inconsistent.append(cid)
    _safe_print(f"  {len(inconsistent)}/{len(by_concept)} concepts are "
                  f"INCONSISTENT across formats (same fact, different "
                  f"projection call depending on prompt shape)")
    if inconsistent and len(inconsistent) <= 6:
        for cid in inconsistent:
            calls = [(r["format"], r["predicted"]) for r in by_concept[cid]]
            _safe_print(f"    {cid}: {calls}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump({
                "dataset": args.dataset,
                "projection": args.projection,
                "axis": args.axis,
                "n_probes": n,
                "overall_accuracy": overall_correct / n,
                "per_format": per_format_summary,
                "inconsistent_concepts": inconsistent,
                "per_row": per_row,
            }, f, indent=2)
        _safe_print(f"Saved analysis to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

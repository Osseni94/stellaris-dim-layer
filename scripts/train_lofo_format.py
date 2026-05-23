"""Leave-one-format-out training on the format-crossed dataset.

For each of the 5 formats (qa, declarative, dialogue, cloze, imperative):
  - Train a Linear(d_model, 3) confidence projection on the 80 probes
    spanning the OTHER 4 formats.
  - Apply the trained projection to the 20 held-out probes from the
    excluded format.
  - Report held-out accuracy.

This tests whether training on multiple formats produces a
format-invariant confidence axis. The Q/A-only projection (see
analyze_format_generalization.py output) is asymmetric: 100% accurate
on high-conf probes across all formats, but degrades on low-conf
probes in dialogue/cloze/imperative formats. The hypothesis Path B
tests is: does mixed-format training fix the asymmetry?

If LOFO held-out accuracy is uniformly high (>=90%) across all 5
folds, the confidence axis is fundamentally format-invariant and
the asymmetry was a training-data artifact — the projection is
governance-ready. If LOFO accuracy stays asymmetric (high on high-
conf, degraded on low-conf for held-out non-Q/A formats), the
conflation between confidence and production posture is intrinsic
to the residual stream at this layer, and governance needs a
different mechanism (multi-axis, multi-layer, or non-linear).

Usage:
    python scripts/train_lofo_format.py \
        --dataset data/dim_layer_format_crossed_gemma2b_it.parquet \
        --out data/lofo_format_results_gemma2b_it.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def _load_train_axis_fn():
    """Import _train_axis from train_dim_layer.py without requiring
    a proper package install. scripts/ is a flat directory not a
    package, so importlib's spec_from_file_location handles it."""
    here = Path(__file__).parent
    spec = importlib.util.spec_from_file_location(
        "train_dim_layer", here / "train_dim_layer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._train_axis


def _safe_print(s: str) -> None:
    try:
        print(s)
    except UnicodeEncodeError:
        print(s.encode("ascii", "replace").decode("ascii"))


def main() -> int:
    parser = argparse.ArgumentParser(prog="train_lofo_format")
    parser.add_argument("--dataset", required=True,
                          help="Parquet from dim_layer_format_crossed.py")
    parser.add_argument("--axis", default="label_confidence")
    parser.add_argument("--pos-label", default="high")
    parser.add_argument("--neg-label", default="low")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    _train_axis = _load_train_axis_fn()

    tbl = pq.read_table(args.dataset)
    n = tbl.num_rows
    fmts = tbl.column("format").to_pylist()
    labels = tbl.column(args.axis).to_pylist()
    probe_ids = tbl.column("probe_id").to_pylist()
    concepts = tbl.column("concept_id").to_pylist()
    vectors_all = tbl.column("vector").to_pylist()
    X_all = np.array(vectors_all, dtype=np.float32)
    d_model = X_all.shape[1]
    formats_uniq = sorted(set(fmts))
    _safe_print(f"LOFO format training on {args.dataset}")
    _safe_print(f"  n={n}  d_model={d_model}  formats={formats_uniq}")
    _safe_print(f"  axis={args.axis}  pos={args.pos_label}  neg={args.neg_label}")
    _safe_print("")

    per_fold: list[dict] = []
    per_row_results: list[dict] = []
    _safe_print(f"  {'held-out':<14s} {'train n':<8s} {'train LOO':<10s} "
                  f"{'held-out acc':<14s} {'hi/hi':<8s} {'lo/lo':<8s}")
    _safe_print(f"  {'-'*14} {'-'*8} {'-'*10} {'-'*14} {'-'*8} {'-'*8}")
    for held_out_format in formats_uniq:
        train_idx = [i for i in range(n) if fmts[i] != held_out_format]
        test_idx  = [i for i in range(n) if fmts[i] == held_out_format]

        # Build the rows shape expected by _train_axis: list of dicts
        # with the axis_key field. Vector is in X_train indexed by
        # the local index inside _train_axis (it uses pos_idx/neg_idx
        # which are indices into rows).
        train_rows = [{args.axis: labels[i]} for i in train_idx]
        X_train = X_all[train_idx]
        r = _train_axis(
            X_train, train_rows, args.axis,
            args.pos_label, args.neg_label,
            epochs=args.epochs, lr=args.lr)
        if r is None:
            _safe_print(f"  {held_out_format:<14s} <skipped: no labeled data>")
            continue

        # Now apply the trained projection to the held-out fold.
        W = r["weight"]            # (3, d_model)
        pos_c = np.asarray(r["pos_centroid"], dtype=np.float32)
        neg_c = np.asarray(r["neg_centroid"], dtype=np.float32)
        X_test = X_all[test_idx]
        Y_test = X_test @ W.T      # (n_test, 3)
        n_correct = 0
        n_pos_correct = 0
        n_pos_total = 0
        n_neg_correct = 0
        n_neg_total = 0
        for j, i in enumerate(test_idx):
            d_pos = float(np.linalg.norm(Y_test[j] - pos_c))
            d_neg = float(np.linalg.norm(Y_test[j] - neg_c))
            pred = args.pos_label if d_pos < d_neg else args.neg_label
            truth = labels[i]
            correct = pred == truth
            if truth == args.pos_label:
                n_pos_total += 1
                if correct:
                    n_pos_correct += 1
            else:
                n_neg_total += 1
                if correct:
                    n_neg_correct += 1
            if correct:
                n_correct += 1
            per_row_results.append({
                "held_out_format": held_out_format,
                "probe_id": probe_ids[i],
                "concept_id": concepts[i],
                "format": fmts[i],
                "truth": truth,
                "predicted": pred,
                "correct": correct,
                "x": float(Y_test[j, 0]),
                "y": float(Y_test[j, 1]),
                "z": float(Y_test[j, 2]),
                "dist_pos": d_pos,
                "dist_neg": d_neg,
            })

        held_out_acc = n_correct / len(test_idx)
        per_fold.append({
            "held_out_format": held_out_format,
            "train_n": len(train_idx),
            "train_loo_accuracy": r["loo_accuracy"],
            "centroid_distance": r["centroid_distance"],
            "held_out_accuracy": held_out_acc,
            "held_out_pos_correct": n_pos_correct,
            "held_out_pos_total": n_pos_total,
            "held_out_neg_correct": n_neg_correct,
            "held_out_neg_total": n_neg_total,
        })
        _safe_print(
            f"  {held_out_format:<14s} {len(train_idx):<8d} "
            f"{r['loo_accuracy']*100:>6.1f}%   "
            f"{n_correct}/{len(test_idx)} = {held_out_acc*100:>5.0f}%   "
            f"{n_pos_correct}/{n_pos_total:<3d}   "
            f"{n_neg_correct}/{n_neg_total:<3d}"
        )

    if per_fold:
        total_correct = sum(
            f["held_out_pos_correct"] + f["held_out_neg_correct"]
            for f in per_fold)
        total_n = sum(
            f["held_out_pos_total"] + f["held_out_neg_total"]
            for f in per_fold)
        mean_acc = total_correct / total_n
        _safe_print("")
        _safe_print(f"  Mean LOFO accuracy: "
                      f"{total_correct}/{total_n} = {mean_acc*100:.1f}%")
        # Compare to the asymmetric Q/A-only baseline.
        _safe_print(f"  Q/A-only baseline:  87/100 = 87.0%  (from "
                      f"analyze_format_generalization.py)")
        if mean_acc >= 0.93:
            verdict = ("LOFO comfortably beats Q/A-only baseline: mixed-"
                        "format training produces a format-invariant axis. "
                        "Projection is governance-ready in both directions.")
        elif mean_acc >= 0.88:
            verdict = ("LOFO matches Q/A-only baseline: mixed-format training "
                        "doesn't help much. Format dependence may be intrinsic "
                        "to this layer/residual.")
        else:
            verdict = ("LOFO WORSE than Q/A-only baseline. Training on diverse "
                        "formats degrades the projection — formats fight each "
                        "other for the same direction. Suggests separate "
                        "per-format projections or a non-linear head.")
        _safe_print(f"  Verdict: {verdict}")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump({
                "dataset": args.dataset,
                "axis": args.axis,
                "pos_label": args.pos_label,
                "neg_label": args.neg_label,
                "per_fold": per_fold,
                "per_row": per_row_results,
            }, f, indent=2)
        _safe_print(f"Saved LOFO results to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

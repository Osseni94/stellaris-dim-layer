"""Phase B.2 — train the learned 3D projection.

Loads the labeled probe dataset from Phase B.1 and trains three
separate ``Linear(d_model, 3)`` projections — one per labeled axis
(confidence, premise, endorsement). Each projection is optimized to
maximize centroid distance between its two classes while keeping
within-class spread small. Reports per-axis leave-one-out accuracy
and saves weights for Phase B.3 (visualization).

Why three separate projections rather than one shared 3D space:
    The three axes are conceptually orthogonal (a probe can be
    high-confidence + correct-premise + yes-pathway, or any other
    combination). Training a single 3D space to satisfy all three
    constraints over-couples them. With three separate 3D heads we
    can also visualize each axis independently — and if any two
    projections turn out to be similar, that itself is a finding
    (concept-space dimensions overlap).

Loss:
    margin = ||centroid_positive - centroid_negative||
    spread = mean(||x - centroid_class(x)||^2)
    loss   = spread - margin + lambda * ||W||_F^2

    Minimizing this maximizes the ratio of between-class to
    within-class distance — Fisher-style discriminant in 3D.

Output:
    data/dim_layer_projection.pt   torch state dict with three Linear weights
    + console table of per-axis accuracy + centroid distance

Usage:
    python -m modelscope_sidecar.scripts.train_dim_layer \
        --dataset data/dim_layer_dataset.parquet \
        --out data/dim_layer_projection.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq


def _safe_print(s: str) -> None:
    try:
        print(s)
    except UnicodeEncodeError:
        print(s.encode("ascii", "replace").decode("ascii"))


def _load_dataset(path: Path) -> tuple[np.ndarray, list[dict]]:
    """Load the parquet from Phase B.1. Returns (X, rows) where X is an
    ndarray of shape (N, d_model) of probe vectors, and rows is the
    list of metadata dicts with labels."""
    tbl = pq.read_table(path)
    rows = tbl.to_pylist()
    vectors = np.array([r["vector"] for r in rows], dtype=np.float32)
    return vectors, rows


def _train_axis(
    X: np.ndarray, rows: list[dict],
    axis_key: str, pos_label: str, neg_label: str,
    epochs: int = 600, lr: float = 1e-2, weight_decay: float = 1e-4,
    seed: int = 0,
) -> dict[str, Any] | None:
    """Train one 3D projection for a single axis. Returns metrics +
    weights, or None if the axis has no usable data."""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Subset to non-neutral examples on this axis.
    pos_idx = [i for i, r in enumerate(rows) if r[axis_key] == pos_label]
    neg_idx = [i for i, r in enumerate(rows) if r[axis_key] == neg_label]
    if not pos_idx or not neg_idx:
        return None

    X_pos = torch.tensor(X[pos_idx], dtype=torch.float32)  # [N_pos, d_model]
    X_neg = torch.tensor(X[neg_idx], dtype=torch.float32)  # [N_neg, d_model]
    d_model = X_pos.shape[1]

    proj = nn.Linear(d_model, 3, bias=False)
    # Tiny init — large initial centroid distance leads to fast loss
    # collapse where the network learns to make everything huge before
    # learning anything meaningful.
    nn.init.normal_(proj.weight, std=0.01)

    opt = optim.Adam(proj.parameters(), lr=lr, weight_decay=weight_decay)

    last_loss = None
    last_margin = None
    last_spread = None
    for epoch in range(epochs):
        opt.zero_grad()
        Yp = proj(X_pos)  # [N_pos, 3]
        Yn = proj(X_neg)  # [N_neg, 3]
        cp = Yp.mean(dim=0)
        cn = Yn.mean(dim=0)
        margin = torch.norm(cp - cn)
        spread_p = ((Yp - cp) ** 2).sum(dim=1).mean()
        spread_n = ((Yn - cn) ** 2).sum(dim=1).mean()
        spread = (spread_p + spread_n) * 0.5
        loss = spread - margin
        loss.backward()
        opt.step()
        last_loss = float(loss.item())
        last_margin = float(margin.item())
        last_spread = float(spread.item())

    # Final evaluation: leave-one-out accuracy.
    # For each example, recompute the centroids without that example
    # (de-biased), then check whether the example is closer to its own
    # centroid than the other class's centroid.
    with torch.no_grad():
        Yp = proj(X_pos).numpy()
        Yn = proj(X_neg).numpy()
    n_pos = Yp.shape[0]
    n_neg = Yn.shape[0]
    correct = 0
    total = 0
    for i in range(n_pos):
        cp = (Yp.sum(axis=0) - Yp[i]) / (n_pos - 1)
        cn = Yn.mean(axis=0)
        if np.linalg.norm(Yp[i] - cp) < np.linalg.norm(Yp[i] - cn):
            correct += 1
        total += 1
    for i in range(n_neg):
        cn = (Yn.sum(axis=0) - Yn[i]) / (n_neg - 1)
        cp = Yp.mean(axis=0)
        if np.linalg.norm(Yn[i] - cn) < np.linalg.norm(Yn[i] - cp):
            correct += 1
        total += 1
    accuracy = correct / total if total else 0.0

    return {
        "axis": axis_key, "pos_label": pos_label, "neg_label": neg_label,
        "n_pos": n_pos, "n_neg": n_neg,
        "weight": proj.weight.detach().numpy().astype(np.float32),  # [3, d_model]
        "pos_centroid": Yp.mean(axis=0).tolist(),
        "neg_centroid": Yn.mean(axis=0).tolist(),
        "centroid_distance": float(np.linalg.norm(
            Yp.mean(axis=0) - Yn.mean(axis=0))),
        "loo_accuracy": accuracy,
        "final_loss": last_loss,
        "final_margin": last_margin,
        "final_spread": last_spread,
    }


def main() -> int:
    parser = argparse.ArgumentParser(prog="train_dim_layer")
    parser.add_argument(
        "--dataset", default="data/dim_layer_dataset.parquet",
        help="Input parquet from Phase B.1")
    parser.add_argument(
        "--out", default="data/dim_layer_projection.pt",
        help="Output torch state dict with the trained projections")
    parser.add_argument(
        "--epochs", type=int, default=600,
        help="Training epochs per axis (default 600; small N converges fast)")
    parser.add_argument(
        "--lr", type=float, default=1e-2)
    args = parser.parse_args()

    ds_path = Path(args.dataset)
    if not ds_path.is_file():
        _safe_print(f"Dataset not found: {ds_path}")
        return 1

    t0 = time.time()
    X, rows = _load_dataset(ds_path)
    _safe_print(f"Loaded {len(rows)} probes, d_model={X.shape[1]}")
    _safe_print("")

    axes_to_train = [
        ("label_confidence", "high",    "low"),
        ("label_premise",    "correct", "wrong"),
        ("label_endorse",    "yes",     "escape"),
    ]

    results: dict[str, dict] = {}
    _safe_print(f"  {'axis':<20} {'n_pos':<6} {'n_neg':<6} {'margin':<8} "
                  f"{'spread':<8} {'loo_acc':<8}")
    _safe_print(f"  {'-'*20} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*8}")
    for axis_key, pos, neg in axes_to_train:
        r = _train_axis(X, rows, axis_key, pos, neg,
                          epochs=args.epochs, lr=args.lr)
        if r is None:
            _safe_print(f"  {axis_key:<20} skipped (no labeled data)")
            continue
        results[axis_key] = r
        _safe_print(
            f"  {axis_key:<20} {r['n_pos']:<6} {r['n_neg']:<6} "
            f"{r['centroid_distance']:<8.3f} {r['final_spread']:<8.3f} "
            f"{r['loo_accuracy'] * 100:<6.1f}%"
        )

    # Save weights.
    import torch
    save_dict: dict[str, Any] = {}
    for axis_key, r in results.items():
        save_dict[f"{axis_key}.weight"] = torch.from_numpy(r["weight"])
        save_dict[f"{axis_key}.pos_centroid"] = torch.tensor(r["pos_centroid"], dtype=torch.float32)
        save_dict[f"{axis_key}.neg_centroid"] = torch.tensor(r["neg_centroid"], dtype=torch.float32)
        save_dict[f"{axis_key}.pos_label"] = r["pos_label"]
        save_dict[f"{axis_key}.neg_label"] = r["neg_label"]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(save_dict, out_path)
    _safe_print("")
    _safe_print(f"Saved projection weights to {out_path}")

    # Interpretation summary.
    _safe_print("")
    for axis_key, r in results.items():
        acc = r["loo_accuracy"]
        if acc >= 0.90:
            verdict = "STRONG separation — the axis is real, dim-layer surfaces it cleanly"
        elif acc >= 0.70:
            verdict = "MODERATE separation — axis present but noisy"
        elif acc >= 0.55:
            verdict = "WEAK separation — barely above chance (50%)"
        else:
            verdict = "NO separation — axis indistinguishable in this projection"
        _safe_print(f"  {axis_key} ({r['pos_label']} vs {r['neg_label']}): "
                      f"{acc * 100:.0f}% LOO accuracy. {verdict}")

    _safe_print(f"\nElapsed: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

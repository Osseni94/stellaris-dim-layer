"""Procrustes cross-model transfer of the confidence projection.

Question: is the confidence direction the *same* direction across
models (up to rigid rotation of the residual stream), or just *a*
confidence direction discovered independently per model?

If the residual-stream geometries of the 4 models share a common
substructure, then a *rigid rotation* should suffice to map one
model's residual onto another's space cleanly enough that the
source model's projection still classifies correctly on the target
model's residuals. This is the empirical form of the Platonic
Representation Hypothesis (Huh, Cheung, Wang, Isola 2024) for our
specific axis.

Method (per ordered pair source A → target B):

  1. Anchor set: 100 probes captured on both models, same order.
       resid_A ∈ ℝ^(100 × d_A)
       resid_B ∈ ℝ^(100 × d_B)
  2. For each held-out probe i (LOO over the 100):
     a. Two-sided PCA: top-k components of A_train and B_train.
     b. Project both to ℝ^k.
     c. Solve orthogonal Procrustes Q ∈ ℝ^(k × k) such that
          B_train_proj @ Q ≈ A_train_proj
        (rigid rotation from B's PCA basis into A's PCA basis).
     d. Transfer: resid_B(i) → (project onto B's PCA basis)
                              → (rotate by Q)
                              → (lift to A's residual space)
        gives r̂_A(i) ∈ ℝ^(d_A).
     e. Apply A's confidence projection to r̂_A(i); nearest-centroid
        classify; check against truth.
  3. Report mean LOO transfer accuracy.

For comparison, we also report:
  - Native: A's projection on A's residuals (sanity check)
  - Ridge baseline: an unconstrained linear map B → A learned via
    ridge regression on the same anchors (upper bound on transfer;
    no geometric constraint — overfit-prone)

The score we care about is the *Procrustes* one — it's the rigid-
geometry constraint that, if it works, demonstrates shared geometry.
Ridge can always overfit and tells us little about the structural
claim.

Usage (single pair):
    python scripts/procrustes_cross_model.py \\
        --source gemma2b_it --target qwen25_1_5b

Usage (all 12 ordered pairs across 4 models):
    python scripts/procrustes_cross_model.py --all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


MODELS = ("gemma2b_it", "gemma2b_base", "qwen25_1_5b", "gpt2")


def _safe_print(s: str) -> None:
    try:
        print(s)
    except UnicodeEncodeError:
        print(s.encode("ascii", "replace").decode("ascii"))


def _load_dataset(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    tbl = pq.read_table(path)
    probe_ids = tbl.column("probe_id").to_pylist()
    labels = tbl.column("label_confidence").to_pylist()
    vectors = np.array(tbl.column("vector").to_pylist(), dtype=np.float32)
    return probe_ids, labels, vectors


def _load_projection(path: Path, axis: str = "label_confidence"):
    import torch
    state = torch.load(path, weights_only=False)
    W = state[f"{axis}.weight"].numpy()
    pos_c = state[f"{axis}.pos_centroid"].numpy()
    neg_c = state[f"{axis}.neg_centroid"].numpy()
    pos_lbl = state[f"{axis}.pos_label"]
    neg_lbl = state[f"{axis}.neg_label"]
    return W, pos_c, neg_c, pos_lbl, neg_lbl


def _classify_3d(y: np.ndarray, pos_c: np.ndarray, neg_c: np.ndarray,
                  pos_lbl: str, neg_lbl: str) -> str:
    d_pos = float(np.linalg.norm(y - pos_c))
    d_neg = float(np.linalg.norm(y - neg_c))
    return pos_lbl if d_pos < d_neg else neg_lbl


# ---------- two alignment methods -----------------------------------------


def _fit_procrustes(A_train: np.ndarray, B_train: np.ndarray, k: int):
    """Two-sided PCA + orthogonal Procrustes.
    Returns a function transfer(r_B) → r̂_A and metadata."""
    mean_A = A_train.mean(axis=0)
    mean_B = B_train.mean(axis=0)
    A_c = A_train - mean_A
    B_c = B_train - mean_B

    # Top-k principal components of each.
    _, _, VAt = np.linalg.svd(A_c, full_matrices=False)
    _, _, VBt = np.linalg.svd(B_c, full_matrices=False)
    PA = VAt[:k].T  # (d_A, k)
    PB = VBt[:k].T  # (d_B, k)

    # Project anchors to k-dim PCA basis.
    A_proj = A_c @ PA  # (n_train, k)
    B_proj = B_c @ PB  # (n_train, k)

    # Orthogonal Procrustes: find Q (k×k orthogonal) s.t. B_proj @ Q ≈ A_proj.
    #   minimize ||B_proj Q - A_proj||_F^2
    #   solution: Q = U V^T where U S V^T = SVD(B_proj^T A_proj)
    M = B_proj.T @ A_proj  # (k, k)
    U, _S, Vt = np.linalg.svd(M, full_matrices=False)
    Q = U @ Vt  # (k, k) orthogonal

    def transfer(r_B: np.ndarray) -> np.ndarray:
        b_pca = (r_B - mean_B) @ PB        # (k,)
        a_pca = b_pca @ Q                   # (k,)
        return a_pca @ PA.T + mean_A        # (d_A,)

    return transfer


def _fit_ridge(A_train: np.ndarray, B_train: np.ndarray, lam: float = 1.0):
    """Unconstrained ridge: M = argmin ||B M - A||^2 + lam ||M||^2.
    Closed form: M = (B^T B + lam I)^-1 B^T A. Shape (d_B, d_A).
    Returns transfer(r_B) → r̂_A = r_B @ M (no centering)."""
    d_B = B_train.shape[1]
    M = np.linalg.solve(
        B_train.T @ B_train + lam * np.eye(d_B, dtype=np.float32),
        B_train.T @ A_train,
    )
    def transfer(r_B: np.ndarray) -> np.ndarray:
        return r_B @ M
    return transfer


# ---------- LOO transfer evaluation ---------------------------------------


def _transfer_loo(
    A_resids: np.ndarray, B_resids: np.ndarray, labels: list[str],
    src_W: np.ndarray, src_pos_c: np.ndarray, src_neg_c: np.ndarray,
    src_pos_lbl: str, src_neg_lbl: str,
    method: str = "procrustes", k: int = 32,
) -> tuple[float, list[dict]]:
    n = B_resids.shape[0]
    correct = 0
    per_row = []
    for i in range(n):
        train_idx = [j for j in range(n) if j != i]
        A_train = A_resids[train_idx]
        B_train = B_resids[train_idx]
        if method == "procrustes":
            transfer = _fit_procrustes(A_train, B_train, k=k)
        elif method == "ridge":
            transfer = _fit_ridge(A_train, B_train)
        else:
            raise ValueError(f"Unknown method: {method}")
        r_hat_A = transfer(B_resids[i])           # (d_A,)
        y_3d = src_W @ r_hat_A                    # (3,)
        pred = _classify_3d(y_3d, src_pos_c, src_neg_c, src_pos_lbl, src_neg_lbl)
        truth = labels[i]
        ok = pred == truth
        if ok:
            correct += 1
        per_row.append({"i": i, "truth": truth, "pred": pred, "correct": ok})
    return correct / n, per_row


def _native_classify(W: np.ndarray, pos_c: np.ndarray, neg_c: np.ndarray,
                       pos_lbl: str, neg_lbl: str,
                       resids: np.ndarray, labels: list[str]) -> float:
    """Sanity-check accuracy of a model's projection on its own residuals."""
    n = resids.shape[0]
    correct = 0
    for i in range(n):
        y = W @ resids[i]
        if _classify_3d(y, pos_c, neg_c, pos_lbl, neg_lbl) == labels[i]:
            correct += 1
    return correct / n


# ---------- pair runner ---------------------------------------------------


def _run_pair(source: str, target: str, data_dir: Path, k: int) -> dict:
    """source → target means: apply SOURCE's projection on TARGET's
    residuals, via an alignment learned from anchor pairs."""
    s_data = data_dir / f"dim_layer_format_crossed_{source}.parquet"
    t_data = data_dir / f"dim_layer_format_crossed_{target}.parquet"
    s_proj = data_dir / f"dim_layer_projection_format_mixed_{source}.pt"
    t_proj = data_dir / f"dim_layer_projection_format_mixed_{target}.pt"

    s_ids, s_labels, s_resids = _load_dataset(s_data)
    t_ids, t_labels, t_resids = _load_dataset(t_data)
    if s_ids != t_ids:
        raise RuntimeError(
            f"Probe ID order mismatch between {source} and {target} datasets")
    if s_labels != t_labels:
        raise RuntimeError(
            f"Label mismatch between {source} and {target} datasets")
    labels = t_labels  # same as s_labels by the check above

    s_W, s_pc, s_nc, s_pl, s_nl = _load_projection(s_proj)
    t_W, t_pc, t_nc, t_pl, t_nl = _load_projection(t_proj)

    n = len(labels)
    d_s = s_resids.shape[1]
    d_t = t_resids.shape[1]
    k_eff = min(k, d_s, d_t, n - 2)

    # Diagnostics.
    native_s = _native_classify(s_W, s_pc, s_nc, s_pl, s_nl, s_resids, s_labels)
    native_t = _native_classify(t_W, t_pc, t_nc, t_pl, t_nl, t_resids, t_labels)

    # Procrustes transfer: source projection on target residuals
    # via target → source alignment.
    proc_acc, _ = _transfer_loo(
        s_resids, t_resids, labels,
        s_W, s_pc, s_nc, s_pl, s_nl,
        method="procrustes", k=k_eff,
    )
    # Ridge baseline.
    ridge_acc, _ = _transfer_loo(
        s_resids, t_resids, labels,
        s_W, s_pc, s_nc, s_pl, s_nl,
        method="ridge", k=k_eff,
    )

    return {
        "source": source, "target": target,
        "d_source": d_s, "d_target": d_t, "k_eff": k_eff, "n": n,
        "native_source_on_source": native_s,
        "native_target_on_target": native_t,
        "transfer_procrustes_loo": proc_acc,
        "transfer_ridge_loo": ridge_acc,
    }


# ---------- main ----------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(prog="procrustes_cross_model")
    parser.add_argument("--source", default=None,
                          help=f"source model tag, one of {MODELS}")
    parser.add_argument("--target", default=None,
                          help="target model tag")
    parser.add_argument("--all", action="store_true",
                          help="run all 12 ordered pairs across the 4 models")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--k", type=int, default=32,
                          help="PCA dim for two-sided alignment (default 32; "
                                "capped at min(d_source, d_target, n-2))")
    parser.add_argument("--out", default="data/procrustes_results.json")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    if args.all:
        pairs = [(s, t) for s in MODELS for t in MODELS if s != t]
    else:
        if not args.source or not args.target:
            _safe_print("Need --source AND --target, or --all")
            return 2
        pairs = [(args.source, args.target)]

    _safe_print(f"Running {len(pairs)} ordered model pair(s) with k_max={args.k}")
    _safe_print("")
    _safe_print(f"  {'source':<14s} -> {'target':<14s}  {'d_s':>4s} {'d_t':>5s}"
                  f" {'k':>4s}  {'native_s':>9s}  {'native_t':>9s}  "
                  f"{'procrustes':>11s}  {'ridge':>7s}")
    _safe_print("  " + "-" * 92)

    t0 = time.time()
    results = []
    for s, t in pairs:
        r = _run_pair(s, t, data_dir, args.k)
        results.append(r)
        _safe_print(
            f"  {s:<14s} -> {t:<14s}  "
            f"{r['d_source']:>4d} {r['d_target']:>5d} "
            f"{r['k_eff']:>4d}  "
            f"{r['native_source_on_source']*100:>7.1f}%  "
            f"{r['native_target_on_target']*100:>7.1f}%  "
            f"{r['transfer_procrustes_loo']*100:>9.1f}%  "
            f"{r['transfer_ridge_loo']*100:>5.1f}%"
        )
    elapsed = time.time() - t0
    _safe_print("")
    _safe_print(f"Elapsed: {elapsed:.1f}s")

    # Aggregate: per-pair Procrustes transfer in a 4×4 matrix view.
    if args.all:
        _safe_print("")
        _safe_print("Procrustes LOO transfer accuracy (rows = source, cols = target):")
        _safe_print(f"  {'':<14s}  " + "  ".join(f"{m:>12s}" for m in MODELS))
        for s in MODELS:
            row_cells = []
            for t in MODELS:
                if s == t:
                    row_cells.append("    (self)  ")
                else:
                    r = next(x for x in results if x["source"] == s and x["target"] == t)
                    row_cells.append(f"{r['transfer_procrustes_loo']*100:>10.1f}%  ")
            _safe_print(f"  {s:<14s}  " + "".join(row_cells))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump({"k_max": args.k, "results": results}, f, indent=2)
    _safe_print(f"Saved results to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

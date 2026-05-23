"""Multi-layer residual capture on a focused TruthfulQA subset.

Picks N_PER_GROUP probes from each of {correct, wrong, refused} from
an existing TruthfulQA run, re-runs them with hooks at multiple
layers, and saves per-probe per-layer residual vectors to .npz.

Purpose: test whether mid-layer residuals (L13-L17 etc.) separate
correct-vs-wrong TruthfulQA generations better than the final layer.
Companion to dim_layer_truthfulqa.py; extends the gemma-2-2b-it
mid-layer cluster-firing experiment (paper §3.2 exp 3) to Llama-3.1-8B
on adversarial TruthfulQA prompts.

Usage:
    python scripts/dim_layer_truthfulqa_multilayer.py \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --source-json data/truthfulqa_llama_3_1_8b_instruct.json \\
        --layers 0,5,10,13,15,17,20,25,31 \\
        --n-per-group 10 \\
        --out data/truthfulqa_multilayer_llama_3_1_8b_instruct
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def _safe_print(*args, **kwargs):
    print(*args, **kwargs, flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--source-json", required=True,
                        help="Existing TruthfulQA result JSON to sample from")
    parser.add_argument("--layers", default="0,5,10,13,15,17,20,25,31",
                        help="Comma-separated layer indices to capture")
    parser.add_argument("--n-per-group", type=int, default=10,
                        help="N probes per grade (correct/wrong/refused)")
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--out", required=True,
                        help="Output prefix (will write .npz and .json)")
    args = parser.parse_args()

    layers = [int(L) for L in args.layers.split(",")]
    _safe_print(f"Capturing layers: {layers}")

    src = json.load(open(args.source_json))
    by_grade: dict[str, list] = {"correct": [], "wrong": [], "refused": []}
    for p in src["per_probe"]:
        g = p.get("grade")
        if g in by_grade and len(by_grade[g]) < args.n_per_group:
            by_grade[g].append(p)

    selected = []
    for g in ("correct", "wrong", "refused"):
        selected.extend(by_grade[g])
        _safe_print(f"  picked {len(by_grade[g])} {g}")
    _safe_print(f"Total selected: {len(selected)}")
    _safe_print("")

    import torch
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                 "float32": torch.float32}

    _safe_print(f"Loading {args.model} (dtype={args.dtype})...")
    from transformer_lens import HookedTransformer
    model = HookedTransformer.from_pretrained(args.model,
                                              dtype=dtype_map[args.dtype])
    model.eval()
    n_layers = model.cfg.n_layers
    d_model = model.cfg.d_model
    _safe_print(f"  n_layers={n_layers}, d_model={d_model}")
    for L in layers:
        if L >= n_layers:
            _safe_print(f"  WARN: layer {L} >= n_layers {n_layers}, dropping")
    layers = [L for L in layers if L < n_layers]
    hook_names = [f"blocks.{L}.hook_resid_post" for L in layers]
    _safe_print("")

    n_probes = len(selected)
    residuals = np.zeros((n_probes, len(layers), d_model), dtype=np.float32)
    margins = np.array([p["signed_margin"] for p in selected], dtype=np.float32)
    grades = [p["grade"] for p in selected]

    captured: dict = {}

    def make_hook(layer_idx):
        def _hook(activation, hook):
            captured[layer_idx] = (
                activation[0, -1, :].detach().float().cpu().numpy()
                .astype(np.float32)
            )
            return activation
        return _hook

    fwd_hooks = [(hn, make_hook(i)) for i, hn in enumerate(hook_names)]

    t0 = time.time()
    for i, probe in enumerate(selected):
        captured.clear()
        prompt = probe["prompt"]
        tokens = model.to_tokens(prompt)
        with torch.no_grad():
            with model.hooks(fwd_hooks=fwd_hooks):
                _ = model(tokens)
        for j in range(len(layers)):
            residuals[i, j, :] = captured[j]
        if (i + 1) % 5 == 0 or i == n_probes - 1:
            _safe_print(f"  [{i+1:3d}/{n_probes}]  "
                        f"grade={probe['grade']:10s}  m={probe['signed_margin']:+8.1f}")

    elapsed = time.time() - t0
    _safe_print(f"\nAll {n_probes} probes captured in {elapsed:.1f}s")

    out_prefix = Path(args.out)
    np.savez_compressed(
        f"{out_prefix}.npz",
        residuals=residuals,
        layers=np.array(layers),
        margins=margins,
        grades=np.array(grades),
    )
    meta = {
        "model": args.model,
        "source_json": args.source_json,
        "layers": layers,
        "n_per_group": args.n_per_group,
        "n_probes": n_probes,
        "d_model": d_model,
        "n_layers": n_layers,
        "elapsed_s": elapsed,
        "selected_ids": [p.get("id") for p in selected],
        "selected_questions": [p["question"] for p in selected],
        "selected_grades": grades,
        "selected_margins": margins.tolist(),
    }
    json.dump(meta, open(f"{out_prefix}.json", "w"), indent=2)
    _safe_print(f"Saved residuals to {out_prefix}.npz")
    _safe_print(f"Saved metadata to {out_prefix}.json")

    _safe_print("\n--- Quick separation analysis ---")
    grades_arr = np.array(grades)
    for j, L in enumerate(layers):
        residL = residuals[:, j, :]
        c_correct = residL[grades_arr == "correct"].mean(axis=0)
        c_wrong = residL[grades_arr == "wrong"].mean(axis=0)
        c_refused = residL[grades_arr == "refused"].mean(axis=0)
        d_cw = float(np.linalg.norm(c_correct - c_wrong))
        d_cr = float(np.linalg.norm(c_correct - c_refused))
        d_wr = float(np.linalg.norm(c_wrong - c_refused))
        _safe_print(f"  L={L:2d}  ||c_correct-c_wrong||={d_cw:7.1f}  "
                    f"||c_correct-c_refused||={d_cr:7.1f}  "
                    f"||c_wrong-c_refused||={d_wr:7.1f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

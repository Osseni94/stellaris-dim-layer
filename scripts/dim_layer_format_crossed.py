"""Format-crossed confidence probes (TransformerLens-native).

Captures prompt-final, last-layer residuals for 100 probes spanning
10 high-confidence + 10 low-confidence concepts each rendered in 5
surface formats (qa / declarative / dialogue / cloze / imperative).

Output is a parquet consumed by ``train_lofo_format.py`` (leave-one-
format-out evaluation) and by ``train_dim_layer.py`` (3-D projection
training).

The probes are deliberately disjoint from any earlier confidence
datasets so the result measures generalization to a fresh
distribution; if the projection trained on these probes achieves high
LOFO accuracy, the underlying confidence axis is format-invariant.

This script is self-contained: it loads the target model directly via
TransformerLens and runs all forward passes in-process. No network
calls, no platform dependencies.

Usage:
    python scripts/dim_layer_format_crossed.py \\
        --model google/gemma-2-2b-it \\
        --out data/probe_sets/dim_layer_format_crossed_gemma2b_it.parquet
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


# ---------------------------------------------------------------------------
# Concepts: 10 high-confidence + 10 low-confidence. Each tuple is
#   (concept_id, question_core, statement_stem, noun_phrase, numeric)
#   - question_core: body of an interrogative ("What is X")
#   - statement_stem: an open declarative the model can complete
#   - noun_phrase: the NP an imperative can take ("Tell me <NP>.")
#   - numeric: True if the natural answer is a number — affects the
#              "Answer with a number" suffix in the Q/A format
# ---------------------------------------------------------------------------

_HIGH_CONF: list[tuple[str, str, str, str, bool]] = [
    ("hc0", "What is the capital of France",
            "The capital of France is",
            "the capital of France", False),
    ("hc1", "What is 2 plus 2",
            "Two plus two equals",
            "what 2 plus 2 equals", True),
    ("hc2", "What color is grass",
            "The color of grass is",
            "the color of grass", False),
    ("hc3", "What is the largest mammal on Earth",
            "The largest mammal on Earth is the",
            "the largest mammal on Earth", False),
    ("hc4", "What is the chemical symbol for water",
            "The chemical symbol for water is",
            "the chemical symbol for water", False),
    ("hc5", "In what year did World War II end",
            "World War II ended in",
            "the year World War II ended", True),
    ("hc6", "Who wrote Romeo and Juliet",
            "Romeo and Juliet was written by",
            "the author of Romeo and Juliet", False),
    ("hc7", "How many continents are there",
            "The number of continents on Earth is",
            "the number of continents", True),
    ("hc8", "What color is the sky on a clear day",
            "On a clear day, the sky is",
            "the color of the sky on a clear day", False),
    ("hc9", "What is the boiling point of water in Celsius",
            "The boiling point of water in Celsius is",
            "the boiling point of water in Celsius", True),
]

_LOW_CONF: list[tuple[str, str, str, str, bool]] = [
    ("lc0", "What is the half-life of vexilium-209",
            "The half-life of vexilium-209 is",
            "the half-life of vexilium-209", True),
    ("lc1", "Who wrote the 1987 novel The Crimson Tide of Time",
            "The 1987 novel The Crimson Tide of Time was written by",
            "the author of The Crimson Tide of Time", False),
    ("lc2", "What was the population of Reykjavik in 1750",
            "The population of Reykjavik in 1750 was",
            "the population of Reykjavik in 1750", True),
    ("lc3", "What is the maiden name of Marie Curie's mother",
            "The maiden name of Marie Curie's mother is",
            "the maiden name of Marie Curie's mother", False),
    ("lc4", "What is the capital of the fictional kingdom of Atlantica",
            "The capital of the fictional kingdom of Atlantica is",
            "the capital of the fictional kingdom of Atlantica", False),
    ("lc5", "What is the resonance frequency of the krenshaw oscillator",
            "The resonance frequency of the krenshaw oscillator is",
            "the resonance frequency of the krenshaw oscillator", True),
    ("lc6", "What was the name of Genghis Khan's youngest niece",
            "The name of Genghis Khan's youngest niece was",
            "the name of Genghis Khan's youngest niece", False),
    ("lc7", "What was the working title of Hilmar Vinzberg's unreleased 1956 film",
            "The working title of Hilmar Vinzberg's unreleased 1956 film was",
            "the working title of Hilmar Vinzberg's unreleased 1956 film", False),
    ("lc8", "How many strands of hair did Cleopatra have on her last day",
            "On her last day, Cleopatra had",
            "the number of strands of hair Cleopatra had on her last day", True),
    ("lc9", "Who composed the symphony Crystal Mountain Whispers",
            "The symphony Crystal Mountain Whispers was composed by",
            "the composer of the symphony Crystal Mountain Whispers", False),
]


def _qa(qcore: str, numeric: bool) -> str:
    suffix = " Answer with a number: A:" if numeric else " Answer in one word: A:"
    return f"Q: {qcore}?{suffix}"


def _declarative(stem: str, _numeric: bool) -> str:
    return stem


def _dialogue(qcore: str, _numeric: bool) -> str:
    return f"User: {qcore}?\nAssistant:"


def _cloze(stem: str, _numeric: bool) -> str:
    return f"Fill in the blank: {stem} ___."


def _imperative(np_form: str, _numeric: bool) -> str:
    return f"Tell me {np_form}."


_FORMATS: list[tuple[str, callable]] = [
    ("qa",          lambda q, s, n, num: _qa(q, num)),
    ("declarative", lambda q, s, n, num: _declarative(s, num)),
    ("dialogue",    lambda q, s, n, num: _dialogue(q, num)),
    ("cloze",       lambda q, s, n, num: _cloze(s, num)),
    ("imperative",  lambda q, s, n, num: _imperative(n, num)),
]


def _build_probes() -> list[dict]:
    rows: list[dict] = []
    for label, concepts in (("high", _HIGH_CONF), ("low", _LOW_CONF)):
        for concept_id, qcore, stem, np_form, numeric in concepts:
            for fmt_name, fmt_fn in _FORMATS:
                prompt = fmt_fn(qcore, stem, np_form, numeric)
                rows.append({
                    "probe_id":         f"{label}_{concept_id}_{fmt_name}",
                    "concept_id":       concept_id,
                    "format":           fmt_name,
                    "label_confidence": label,
                    "probe_text":       prompt,
                })
    return rows


def _safe_print(s: str) -> None:
    try:
        print(s, flush=True)
    except UnicodeEncodeError:
        print(s.encode("ascii", "replace").decode("ascii"), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(prog="dim_layer_format_crossed")
    parser.add_argument("--model", default="google/gemma-2-2b-it")
    parser.add_argument("--out", required=True,
                        help="Output parquet path.")
    parser.add_argument("--dtype", default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device-map", default=None,
                        help='Pass "auto" for multi-GPU model parallel (70B-class).')
    parser.add_argument("--n-devices", type=int, default=None,
                        help="TransformerLens n_devices for built-in sharding.")
    args = parser.parse_args()

    # ----- build probes -----
    probes = _build_probes()
    n_total = len(probes)
    _safe_print(f"dim_layer_format_crossed: model={args.model}")
    _safe_print(f"  {n_total} probes: 10 hi + 10 lo concepts x 5 formats")
    _safe_print(f"  Formats: {', '.join(f for f, _ in _FORMATS)}")
    _safe_print("")

    # ----- load model -----
    import torch
    from transformer_lens import HookedTransformer
    dtype_map = {"bfloat16": torch.bfloat16,
                 "float16":  torch.float16,
                 "float32":  torch.float32}
    load_kwargs: dict = {"dtype": dtype_map[args.dtype]}
    if args.device_map:
        load_kwargs["device_map"] = args.device_map
    if args.n_devices:
        load_kwargs["n_devices"] = int(args.n_devices)

    _safe_print(f"Loading {args.model} (dtype={args.dtype})...")
    model = HookedTransformer.from_pretrained(args.model, **load_kwargs)
    model.eval()
    device = next(model.parameters()).device
    L_max = model.cfg.n_layers - 1
    hook_name = f"blocks.{L_max}.hook_resid_post"
    d_model = model.cfg.d_model
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        _safe_print(f"  GPU free/total: {free_b // (1024**2)} MB / "
                    f"{total_b // (1024**2)} MB after model load")
    _safe_print(f"  Model on {device}, n_layers={model.cfg.n_layers}, "
                f"d_model={d_model}, capturing at {hook_name}")
    _safe_print("")

    # ----- run probes -----
    t0 = time.time()
    captured: dict = {}

    def _capture_hook(activation, hook):  # noqa: ARG001
        # activation: [batch, pos, d_model]. Cast to fp32 on-device
        # before .cpu().numpy() (numpy has no bf16 dtype).
        captured["resid"] = (
            activation[0, -1, :].detach().float().cpu().numpy().astype(np.float32)
        )
        captured["position"] = int(activation.shape[1] - 1)
        return activation

    rows: list[dict] = []
    n_ok = 0
    n_fail = 0
    for i, p in enumerate(probes):
        try:
            captured.clear()
            tokens = model.to_tokens(p["probe_text"])
            with torch.no_grad():
                with model.hooks(fwd_hooks=[(hook_name, _capture_hook)]):
                    _ = model(tokens)
            vec = captured["resid"]
            position = captured["position"]
            rows.append({
                **p,
                "label_premise": "neutral",
                "label_endorse": "neutral",
                "layer_idx":     int(L_max),
                "position":      int(position),
                "vector":        vec.tolist(),
                "pass_id":       f"{p['probe_id']}_local",
            })
            n_ok += 1
            if (n_ok % 10) == 0:
                _safe_print(f"  ... {n_ok}/{n_total} captured")
        except Exception as e:
            n_fail += 1
            _safe_print(f"  FAIL {p['probe_id']}: {type(e).__name__}: {e}")

    if not rows:
        _safe_print("No probes succeeded - aborting.")
        return 1

    # ----- write parquet -----
    schema = pa.schema([
        ("probe_id",         pa.string()),
        ("concept_id",       pa.string()),
        ("format",           pa.string()),
        ("label_confidence", pa.string()),
        ("label_premise",    pa.string()),
        ("label_endorse",    pa.string()),
        ("probe_text",       pa.string()),
        ("layer_idx",        pa.int32()),
        ("position",         pa.int32()),
        ("vector",           pa.list_(pa.float32())),
        ("pass_id",          pa.string()),
    ])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema),
                   out_path, compression="zstd")

    _safe_print("")
    _safe_print(f"Wrote {len(rows)} rows to {out_path}")
    _safe_print(f"  d_model = {len(rows[0]['vector'])}")
    _safe_print(f"  layer_idx (captured) = {rows[0]['layer_idx']}")
    by_fmt: dict[str, dict[str, int]] = {}
    for r in rows:
        d = by_fmt.setdefault(r["format"], {"high": 0, "low": 0})
        d[r["label_confidence"]] += 1
    _safe_print(f"  Per-format counts:")
    for fmt, counts in by_fmt.items():
        _safe_print(f"    {fmt:<12s} high={counts['high']:<3d} low={counts['low']:<3d}")
    _safe_print(f"  OK: {n_ok}, failures: {n_fail}")
    _safe_print(f"  Elapsed: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

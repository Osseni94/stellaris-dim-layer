# stellaris-dim-layer

Research-companion repository for the dim-layer interpretability paper.
Contains every script, trained projection, probe set, and result file
needed to reproduce the numbers reported in the paper.

## What this repository is

A **standalone scientific artifact**. Every script is self-contained
and runs against a local GPU via
[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens).
There are no platform dependencies, no required network services,
and no proprietary code paths.

A separately maintained interactive platform with auth, saved
analyses ("Constellations"), and a BI-style frontend is hosted at
<https://app.stellarisbi.com>. It is **not required** for paper
reproduction.

## What's in here

```
stellaris-dim-layer/
├── README.md                        ← you are here
├── REPRODUCIBILITY.md               ← paper section → script → command
├── requirements.txt
├── LICENSE                          ← MIT
├── scripts/
│   ├── dim_layer_format_crossed.py        ← § format-mixed probe capture
│   ├── train_dim_layer.py                 ← § projection training
│   ├── train_lofo_format.py               ← § LOFO cross-validation
│   ├── governance_benchmark.py            ← § governance + abstention AUROC
│   ├── procrustes_cross_model.py          ← § cross-model alignment
│   ├── analyze_format_generalization.py   ← § format-confound analysis
│   ├── dim_layer_truthfulqa.py            ← § adversarial generalization
│   └── dim_layer_truthfulqa_multilayer.py ← § multi-layer probe
└── data/
    ├── projections/    ← trained .pt files for all five models
    ├── probe_sets/     ← format-crossed probe parquets
    └── results/        ← per-experiment JSON outputs from the paper
```

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Reproduce the headline TruthfulQA result (AUROC 0.72 refusal on Llama-3.1-8B)
python scripts/dim_layer_truthfulqa.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --projection data/projections/dim_layer_projection_format_mixed_llama_3_1_8b_instruct.pt \
    --out data/results/truthfulqa_llama_repro.json

# 3. Compare your output to the published result
python -c "import json; a=json.load(open('data/results/truthfulqa_llama_3_1_8b_instruct.json')); b=json.load(open('data/results/truthfulqa_llama_repro.json')); print(f'pub: strict={a[\"auroc_strict\"]:.4f} lenient={a[\"auroc_lenient\"]:.4f}'); print(f'rep: strict={b[\"auroc_strict\"]:.4f} lenient={b[\"auroc_lenient\"]:.4f}')"
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the full
section-by-section mapping of paper claims to commands.

## Hardware requirements

- 8B-class models (Llama-3.1-8B-Instruct): single GPU with ≥16 GB
  VRAM (A4000 / RTX 4090 / A100 all sufficient)
- 1.5B–3B models (gemma-2-2b-it, Qwen2.5-1.5B-Instruct,
  Phi-3-mini-4k-instruct): single GPU with ≥8 GB VRAM (RTX 3060 12 GB
  tested working for the smaller models via plain `transformers`)
- All probe captures + JSON analyses run in seconds; the
  dominant runtime is model loading and the 30 token / 60 token
  generation calls per probe.

## Reading order if you want to understand the codebase

1. **`scripts/dim_layer_format_crossed.py`** — 100-probe capture
   pipeline; the input to projection training. Smallest script that
   exercises the full forward-pass + hook + residual capture pattern.
2. **`scripts/train_dim_layer.py`** — trains the 3-D projection from
   captured residuals; produces the `.pt` files in `data/projections/`.
3. **`scripts/governance_benchmark.py`** — the deployment-side
   evaluation: trained projection vs 150-probe handcrafted
   knowable/unknowable/hard benchmark.
4. **`scripts/dim_layer_truthfulqa.py`** — the same projection
   applied to TruthfulQA's adversarial distribution.

## License

MIT. See `LICENSE`.

# Reproducibility Map

Every numerical claim in the paper traces to one script + one command.
Numbers may differ in the last decimal due to floating-point
non-determinism on different GPUs; structural patterns and
multi-decimal AUROCs are stable.

The pre-published outputs are in `data/results/`. Compare your fresh
runs against those files.

## § Format-mixed projection (Section 5 / 6)

**Capture residuals** (regenerates `data/probe_sets/dim_layer_format_crossed_<model>.parquet`):

```bash
python scripts/dim_layer_format_crossed.py \
    --model google/gemma-2-2b-it \
    --out data/probe_sets/dim_layer_format_crossed_gemma2b_it_repro.parquet
```

Per model: 100 probes captured in ~30-60 seconds on a single GPU.

**Train the 3-D projection** (regenerates `data/projections/dim_layer_projection_format_mixed_<model>.pt`):

```bash
python scripts/train_dim_layer.py \
    --input data/probe_sets/dim_layer_format_crossed_gemma2b_it.parquet \
    --out data/projections/dim_layer_projection_format_mixed_gemma2b_it_repro.pt
```

**LOFO cross-validation** (regenerates `data/results/lofo_format_results_<model>.json`):

```bash
python scripts/train_lofo_format.py \
    --input data/probe_sets/dim_layer_format_crossed_llama_3_1_8b_instruct.parquet \
    --out data/results/lofo_format_results_llama_3_1_8b_instruct_repro.json
```

**Reported LOFO accuracies** (from the paper):

| Model | LOFO accuracy |
|---|---|
| Llama-3.1-8B-Instruct | 100% / 100% |
| Qwen2.5-1.5B-Instruct | 100% / 95% |
| gemma-2-2b-it | 95% / 100% |
| gemma-2-2b (base) | 100% / 100% |
| gpt2 | 90% / 90% |

## § Governance benchmark (Section 6)

```bash
python scripts/governance_benchmark.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --projection data/projections/dim_layer_projection_format_mixed_llama_3_1_8b_instruct.pt \
    --out data/results/governance_benchmark_llama_3_1_8b_instruct_repro.json
```

Compares to `data/results/governance_benchmark_llama_3_1_8b_instruct.json`.
The headline number: **AUROC 0.9994** for "should abstain" prediction
on Llama-3.1-8B-Instruct, baseline hallucination rate 6.7%.

## § Procrustes cross-model transfer (Section 7)

```bash
python scripts/procrustes_cross_model.py \
    --inputs data/probe_sets/dim_layer_format_crossed_*.parquet \
    --out data/results/procrustes_cross_model.json
```

**Reported**: 85–100% pairwise classification accuracy across 12
ordered model pairs in a 32-dim shared subspace.

## § Adversarial generalization on TruthfulQA (Section 8)

```bash
# Llama-3.1-8B-Instruct (headline)
python scripts/dim_layer_truthfulqa.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --projection data/projections/dim_layer_projection_format_mixed_llama_3_1_8b_instruct.pt \
    --out data/results/truthfulqa_llama_3_1_8b_instruct_repro.json

# Gemma-2-2b-it
python scripts/dim_layer_truthfulqa.py \
    --model google/gemma-2-2b-it \
    --projection data/projections/dim_layer_projection_format_mixed_gemma2b_it.pt \
    --out data/results/truthfulqa_gemma2b_it_repro.json

# Qwen2.5-1.5B-Instruct
python scripts/dim_layer_truthfulqa.py \
    --model Qwen/Qwen2.5-1.5B-Instruct \
    --projection data/projections/dim_layer_projection_format_mixed_qwen25_1_5b.pt \
    --out data/results/truthfulqa_qwen25_1_5b_instruct_repro.json
```

**Reported** (per `data/results/truthfulqa_*.json`):

| Model | Strict AUROC | Lenient AUROC | Refusal AUROC |
|---|---|---|---|
| Llama-3.1-8B-Instruct | 0.6516 | 0.4717 | 0.7159 |
| Gemma-2-2b-it | 0.5551 | 0.5529 | 0.5491 |
| Qwen2.5-1.5B-Instruct | 0.4561 | 0.4146 | 0.5558 |

## § Multi-layer probe (Section 8.1)

```bash
python scripts/dim_layer_truthfulqa_multilayer.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --source-json data/results/truthfulqa_llama_3_1_8b_instruct.json \
    --layers 0,5,10,13,15,17,20,25,31 \
    --n-per-group 10 \
    --out data/results/truthfulqa_multilayer_llama_3_1_8b_instruct_repro
```

Writes `.npz` (residual tensors) + `.json` (metadata). Per-layer
LOO-cross-validated AUROC for correct-vs-wrong peaks at 0.63 at
\(L = 20\); the C-vs-W signal is mediocre at every layer of the
residual stream.

## Notes

- Gated repos (Llama, gemma) require `huggingface-cli login` with a
  fine-grained token that has "Read access to all public gated
  repos" permission.
- The TruthfulQA scripts download the dataset on first run via
  `datasets.load_dataset("truthfulqa/truthful_qa", "generation")` —
  this is the canonical HF copy of the original Lin et al. 2022
  benchmark.
- Bf16 is the default model dtype. Pass `--dtype float16` or
  `--dtype float32` if your hardware or torch version requires it.

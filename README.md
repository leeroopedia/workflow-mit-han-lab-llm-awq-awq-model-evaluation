# AWQ Model Evaluation

> Evaluate AWQ-quantized language models on WikiText-2 perplexity and standard NLP benchmarks to measure accuracy after quantization.

## Overview

### What is this?

A self-contained workflow for measuring how much accuracy a large language model loses after being compressed with [AWQ (Activation-aware Weight Quantization)](https://arxiv.org/abs/2306.00978). It loads a model, applies AWQ transforms, quantizes the weights, and runs standardised evaluations to produce a quality score you can compare across configurations.

### Why use this?

Compressing a model from 16-bit to 4-bit weights saves memory and speeds up inference, but it can degrade output quality. Before deploying a quantized model you need to know *how much* quality you lost. This workflow automates that measurement so you can compare bit-widths, group sizes, and model families in a reproducible way.

### When to use this?

Use this workflow whenever you need to verify that an AWQ-quantized model still meets your accuracy requirements — for example:

- After running the AWQ search on a new model family
- When comparing 3-bit vs. 4-bit quantization
- When evaluating different group sizes (64 vs. 128)
- Before deploying a quantized checkpoint to production

**Example use cases:**
- Measure WikiText-2 perplexity of a 4-bit quantized LLaMA-7B
- Run HellaSwag / ARC / WinoGrande / PIQA on a quantized Qwen model
- Compare pseudo-quantized (simulated) vs. real-quantized (packed INT4) accuracy

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with at least 16 GB VRAM (for 7B models)
- A HuggingFace model (local or hub path)
- Pre-computed AWQ search results (`.pt` file from the AWQ quantization workflow)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-mit-han-lab-llm-awq-awq-model-evaluation.git
cd workflow-mit-han-lab-llm-awq-awq-model-evaluation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Evaluate WikiText-2 perplexity with pseudo-quantization
python scripts/evaluate.py \
    --model_path /path/to/llama-7b \
    --load_awq /path/to/awq_results.pt \
    --w_bit 4 --q_group_size 128 \
    --tasks wikitext \
    --output_path results/wikitext_ppl.json
```

---

## Project Structure

```
workflow-mit-han-lab-llm-awq-awq-model-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Reference configuration (documents defaults)
├── scripts/
│   └── evaluate.py               # Main CLI entry point
└── src/
    ├── __init__.py
    ├── models/
    │   ├── __init__.py
    │   └── loader.py             # Model loading & multi-GPU dispatch
    ├── quantization/
    │   ├── __init__.py
    │   ├── awq_transforms.py     # Apply AWQ scale/clip transforms
    │   └── quantizer.py          # Pseudo & real weight quantization
    ├── evaluation/
    │   ├── __init__.py
    │   ├── wikitext_eval.py      # WikiText-2 perplexity evaluation
    │   ├── lm_eval_adaptor.py    # lm-eval-harness BaseLM adapter
    │   └── benchmark_eval.py     # Multi-task benchmark runner
    └── utils/
        ├── __init__.py
        ├── device.py             # Multi-GPU dispatch with CPU offloading
        └── results.py            # JSON result saving & display
```

**Why this structure?** This is an evaluation/benchmarking workflow, so the code is organised by responsibility: model loading, quantization logic, and evaluation backends are kept separate. The `scripts/` directory provides a single CLI entry point, while `src/` contains reusable modules that can also be imported programmatically.

---

## Configuration

The evaluation is driven entirely by CLI flags. The file `config/default.yaml` documents all available parameters and their defaults for reference.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_path` | HuggingFace model identifier or local path | *(required)* |
| `--w_bit` | Quantization bit-width (e.g. 4) | `None` (FP16) |
| `--q_group_size` | Quantization group size | `128` |
| `--q_backend` | `"fake"` (pseudo) or `"real"` (packed INT4) | `"fake"` |
| `--load_awq` | Path to AWQ search results `.pt` file | `None` |
| `--load_quant` | Path to pre-quantized checkpoint `.pt` | `None` |
| `--tasks` | `"wikitext"` or comma-separated lm-eval tasks | *(required)* |
| `--batch_size` | Evaluation batch size | `1` |
| `--num_fewshot` | Few-shot examples for lm-eval tasks | `0` |
| `--seq_len` | Sequence length for WikiText-2 evaluation | `2048` |
| `--output_path` | Save results to this JSON file | `None` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps (which the script handles automatically):

1. **Load Model and AWQ Results** — Load the base HuggingFace model and optionally apply pre-computed AWQ scaling/clipping transforms.
2. **Apply Quantization Mode** — Either pseudo-quantize (round to INT4 but keep FP16 tensors) or real-quantize (pack into INT4 modules).
3. **Run WikiText Perplexity** — Evaluate on WikiText-2 test set using sliding 2048-token windows.
4. **Run Benchmark Tasks** — Optionally evaluate on lm-eval-harness tasks (HellaSwag, ARC, PIQA, etc.).
5. **Report and Save Results** — Display results and save to JSON.

### WikiText-2 Perplexity (pseudo-quantized)

```bash
python scripts/evaluate.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --load_awq awq_cache/llama-2-7b-w4-g128.pt \
    --w_bit 4 --q_group_size 128 \
    --tasks wikitext \
    --output_path results/llama2_7b_w4_ppl.json
```

### lm-eval-harness Benchmarks

```bash
python scripts/evaluate.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --load_awq awq_cache/llama-2-7b-w4-g128.pt \
    --w_bit 4 --q_group_size 128 \
    --tasks piqa,hellaswag,winogrande,arc_easy,arc_challenge \
    --num_fewshot 0 \
    --output_path results/llama2_7b_w4_benchmarks.json
```

### Pre-quantized Checkpoint Evaluation

```bash
python scripts/evaluate.py \
    --model_path meta-llama/Llama-2-7b-hf \
    --load_quant quant_cache/llama-2-7b-w4-g128-v2.pt \
    --w_bit 4 --q_group_size 128 --q_backend real \
    --tasks wikitext \
    --output_path results/llama2_7b_real_quant_ppl.json
```

### Advanced Options

- **Multi-GPU memory limits:**
  ```bash
  python scripts/evaluate.py \
      --model_path meta-llama/Llama-2-70b-hf \
      --load_awq awq_cache/llama-2-70b-w4-g128.pt \
      --w_bit 4 --q_group_size 128 \
      --tasks wikitext \
      --max_memory 0:20GiB 1:20GiB cpu:40GiB
  ```

- **BFloat16 evaluation:**
  ```bash
  python scripts/evaluate.py \
      --model_path meta-llama/Llama-2-7b-hf \
      --dtype bfloat16 \
      --tasks wikitext
  ```

---

## References

- [AWQ: Activation-aware Weight Quantization (arXiv:2306.00978)](https://arxiv.org/abs/2306.00978)
- [mit-han-lab/llm-awq — Source Repository](https://github.com/mit-han-lab/llm-awq)
- [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)

---

## License

This project is released under the MIT License. See the source repository for details.

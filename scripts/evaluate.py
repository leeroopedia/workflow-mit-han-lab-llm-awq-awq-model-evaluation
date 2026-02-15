#!/usr/bin/env python3
"""
Evaluate an AWQ-quantized language model on WikiText-2 or lm-eval-harness tasks.

Usage examples:
    # WikiText-2 perplexity (pseudo-quantized)
    python scripts/evaluate.py \
        --model_path /path/to/llama-7b \
        --load_awq /path/to/awq_results.pt \
        --w_bit 4 --q_group_size 128 \
        --tasks wikitext \
        --output_path results/wikitext_ppl.json

    # lm-eval-harness benchmarks (pseudo-quantized)
    python scripts/evaluate.py \
        --model_path /path/to/llama-7b \
        --load_awq /path/to/awq_results.pt \
        --w_bit 4 --q_group_size 128 \
        --tasks piqa,hellaswag,winogrande,arc_easy,arc_challenge \
        --output_path results/benchmarks.json

    # Evaluate a pre-quantized checkpoint
    python scripts/evaluate.py \
        --model_path /path/to/llama-7b \
        --load_quant /path/to/llama-7b-w4-g128.pt \
        --w_bit 4 --q_group_size 128 --q_backend real \
        --tasks wikitext \
        --output_path results/real_quant_ppl.json
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is importable
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

from src.models.loader import build_model_and_tokenizer
from src.evaluation.wikitext_eval import evaluate_wikitext_perplexity
from src.evaluation.benchmark_eval import evaluate_benchmark_tasks
from src.utils.results import save_results, print_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Model
    parser.add_argument(
        "--model_path", type=str, required=True,
        help="HuggingFace model identifier or local path to the base model.",
    )
    parser.add_argument(
        "--dtype", type=str, default="float16", choices=["float16", "bfloat16"],
        help="Model weight data-type (default: float16).",
    )

    # Quantization
    parser.add_argument(
        "--w_bit", type=int, default=None,
        help="Quantization bit-width (e.g. 4). Omit to evaluate in full precision.",
    )
    parser.add_argument(
        "--q_group_size", type=int, default=128,
        help="Quantization group size (default: 128).",
    )
    parser.add_argument(
        "--no_zero_point", action="store_true",
        help="Disable asymmetric (zero-point) quantization.",
    )
    parser.add_argument(
        "--q_backend", type=str, default="fake", choices=["fake", "real"],
        help="'fake' for pseudo-quantization (FP16), 'real' for packed INT4 (default: fake).",
    )

    # AWQ / checkpoint loading
    parser.add_argument(
        "--load_awq", type=str, default=None,
        help="Path to pre-computed AWQ search results (.pt file).",
    )
    parser.add_argument(
        "--load_quant", type=str, default=None,
        help="Path to a pre-quantized checkpoint (.pt file).",
    )

    # Evaluation
    parser.add_argument(
        "--tasks", type=str, required=True,
        help=(
            "Evaluation tasks. Use 'wikitext' for WikiText-2 perplexity, "
            "or a comma-separated list of lm-eval-harness tasks "
            "(e.g. 'piqa,hellaswag,winogrande,arc_easy,arc_challenge')."
        ),
    )
    parser.add_argument(
        "--batch_size", type=int, default=1,
        help="Evaluation batch size (default: 1).",
    )
    parser.add_argument(
        "--num_fewshot", type=int, default=0,
        help="Number of few-shot examples for lm-eval tasks (default: 0).",
    )
    parser.add_argument(
        "--seq_len", type=int, default=2048,
        help="Sequence length for WikiText-2 evaluation (default: 2048).",
    )

    # Output
    parser.add_argument(
        "--output_path", type=str, default=None,
        help="Path to save results as JSON (optional).",
    )

    # Memory
    parser.add_argument(
        "--max_memory", type=str, nargs="*", default=None,
        help=(
            "Per-device memory limits, e.g. '0:10GiB 1:10GiB cpu:30GiB'. "
            "See https://huggingface.co/docs/accelerate/usage_guides/big_modeling"
        ),
    )

    return parser.parse_args()


def _parse_max_memory(raw: list) -> dict:
    """Convert ``["0:10GiB", "cpu:30GiB"]`` into ``{0: "10GiB", "cpu": "30GiB"}``."""
    if not raw:
        return {}
    pairs = [v.split(":") for v in raw]
    return {(int(k) if k.isdigit() else k): v for k, v in pairs}


def main() -> None:
    args = parse_args()

    q_config = {
        "zero_point": not args.no_zero_point,
        "q_group_size": args.q_group_size,
    }
    max_memory = _parse_max_memory(args.max_memory)

    logger.info("Quantization config: %s", q_config)

    # ── Step 1+2: Load model (and apply AWQ + quantization if needed) ────────
    model, tokenizer = build_model_and_tokenizer(
        model_path=args.model_path,
        dtype=args.dtype,
        w_bit=args.w_bit,
        q_config=q_config,
        q_backend=args.q_backend,
        load_awq=args.load_awq,
        load_quant=args.load_quant,
        max_memory=max_memory,
    )

    # ── Step 3/4: Run evaluation ─────────────────────────────────────────────
    if args.tasks == "wikitext":
        results = evaluate_wikitext_perplexity(
            model, tokenizer, seq_len=args.seq_len,
        )
        print_results(results)
    else:
        task_names = [t.strip() for t in args.tasks.split(",")]
        results = evaluate_benchmark_tasks(
            model=model,
            tokenizer=tokenizer,
            model_name=args.model_path,
            tasks=task_names,
            batch_size=args.batch_size,
            num_fewshot=args.num_fewshot,
        )

    # ── Step 5: Save results ─────────────────────────────────────────────────
    if args.output_path:
        save_results(results, args.output_path, model_path=args.model_path)

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()

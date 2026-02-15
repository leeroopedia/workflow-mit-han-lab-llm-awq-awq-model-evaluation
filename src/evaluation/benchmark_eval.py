"""
Multi-task benchmark evaluation via the EleutherAI lm-eval-harness.

Wraps the model in an ``LMEvalAdaptor`` and runs ``evaluator.simple_evaluate``
on the requested tasks (e.g. HellaSwag, ARC, WinoGrande, PIQA).
"""

import logging
from typing import Any, Dict, List

from lm_eval import evaluator

from .lm_eval_adaptor import LMEvalAdaptor

logger = logging.getLogger(__name__)


def evaluate_benchmark_tasks(
    model,
    tokenizer,
    model_name: str,
    tasks: List[str],
    batch_size: int = 1,
    num_fewshot: int = 0,
) -> Dict[str, Any]:
    """Run lm-eval-harness benchmark tasks.

    Args:
        model: HuggingFace CausalLM (on GPU).
        tokenizer: The matching tokenizer.
        model_name: Human-readable model identifier.
        tasks: List of task names (e.g. ``["piqa", "hellaswag"]``).
        batch_size: Evaluation batch size.
        num_fewshot: Number of few-shot examples per task.

    Returns:
        The results dict from ``evaluator.simple_evaluate``.
    """
    logger.info(
        "Running lm-eval-harness: tasks=%s, batch_size=%d, num_fewshot=%d",
        tasks,
        batch_size,
        num_fewshot,
    )

    lm_eval_model = LMEvalAdaptor(
        model_name=model_name,
        model=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
    )

    results = evaluator.simple_evaluate(
        model=lm_eval_model,
        tasks=tasks,
        batch_size=batch_size,
        no_cache=True,
        num_fewshot=num_fewshot,
    )

    # Print a nicely formatted table
    table = evaluator.make_table(results)
    logger.info("Benchmark results:\n%s", table)
    print(table)

    return results

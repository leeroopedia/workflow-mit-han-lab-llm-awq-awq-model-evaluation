"""
Result serialisation and display helpers.
"""

import json
import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def save_results(
    results: Dict[str, Any],
    output_path: str,
    model_path: Optional[str] = None,
) -> None:
    """Persist evaluation results as a JSON file.

    Args:
        results: Evaluation results dict (from WikiText or lm-eval).
        output_path: Destination file path.
        model_path: If provided, written into ``results["config"]["model"]``
            for reproducibility.
    """
    if model_path is not None:
        results.setdefault("config", {})["model"] = model_path

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info("Results saved to %s", output_path)


def print_results(results: Dict[str, Any]) -> None:
    """Pretty-print evaluation results to stdout."""
    if "ppl" in results:
        print(f"\n{'='*40}")
        print(f"  WikiText-2 Perplexity: {results['ppl']:.4f}")
        print(f"{'='*40}\n")
    else:
        print(json.dumps(results, indent=2))

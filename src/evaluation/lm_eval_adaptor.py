"""
Adapter wrapping a HuggingFace CausalLM for the EleutherAI lm-eval-harness.

Implements the ``BaseLM`` interface expected by
``lm_eval.evaluator.simple_evaluate``.
"""

import logging
from typing import List

import torch
import transformers
from lm_eval.base import BaseLM

logger = logging.getLogger(__name__)


class LMEvalAdaptor(BaseLM):
    """Wrap a HuggingFace model so it can be evaluated by lm-eval-harness.

    Args:
        model_name: A human-readable model identifier (used for max-length heuristics).
        model: The HuggingFace ``PreTrainedModel`` to evaluate.
        tokenizer: The matching HuggingFace tokenizer.
        batch_size: Evaluation batch size.
        max_length: Override for the model's context length (``-1`` = auto-detect).
    """

    def __init__(
        self,
        model_name: str,
        model,
        tokenizer,
        batch_size: int = 1,
        max_length: int = -1,
    ):
        super().__init__()

        self.model_name = model_name
        self.model = model
        self.model.eval()
        self.tokenizer = tokenizer
        self.vocab_size = self.tokenizer.vocab_size
        self._batch_size = batch_size
        self._max_length = max_length

    # -- BaseLM required properties ------------------------------------------

    @property
    def eot_token_id(self) -> int:
        return self.tokenizer.eos_token_id

    @property
    def max_length(self) -> int:
        if self._max_length != -1:
            return self._max_length
        for attr in ("n_ctx", "max_position_embeddings", "n_positions"):
            if hasattr(self.model.config, attr):
                return getattr(self.model.config, attr)
        # Fallback heuristic based on model family
        return 2048

    @property
    def max_gen_toks(self) -> int:
        return 256

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def device(self) -> str:
        return "cuda"

    # -- Tokenization --------------------------------------------------------

    def tok_encode(self, string: str) -> List[int]:
        return self.tokenizer.encode(string, add_special_tokens=False)

    def tok_decode(self, tokens: List[int]) -> str:
        return self.tokenizer.decode(tokens)

    # -- Model calls ---------------------------------------------------------

    def _model_call(self, inps: torch.Tensor) -> torch.Tensor:
        """Run a forward pass and return logits."""
        with torch.no_grad():
            out = self.model(inps)[0]
            # OPT models have extra vocab entries; truncate to standard size
            if "opt" in self.model_name.lower():
                return out[:, :, :50257]
            return out

    def _model_generate(self, context: torch.Tensor, max_length: int, eos_token_id: int):
        """Generate tokens (used for generative tasks)."""
        return self.model.generate(
            context,
            max_length=max_length,
            eos_token_id=eos_token_id,
            do_sample=False,
        )

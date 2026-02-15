"""
WikiText-2 perplexity evaluation.

Tokenises the WikiText-2 test split into fixed-length windows and computes
the per-token cross-entropy loss, reporting the final perplexity score.
"""

import logging
from typing import Dict

import torch
import torch.nn as nn
from datasets import load_dataset
from tqdm import tqdm

logger = logging.getLogger(__name__)

DEFAULT_SEQ_LEN = 2048


def evaluate_wikitext_perplexity(
    model: nn.Module,
    tokenizer,
    seq_len: int = DEFAULT_SEQ_LEN,
) -> Dict[str, float]:
    """Compute WikiText-2 perplexity for *model*.

    Args:
        model: A HuggingFace CausalLM (already on GPU).
        tokenizer: The corresponding tokenizer.
        seq_len: Evaluation sequence length (default 2048).

    Returns:
        A dict ``{"ppl": <float>}`` with the perplexity score.
    """
    logger.info("Loading WikiText-2 test split")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    test_text = "\n\n".join(dataset["text"])
    test_enc = tokenizer(test_text, return_tensors="pt")
    test_ids = test_enc.input_ids.to(model.device)

    model.seqlen = seq_len
    n_samples = test_ids.numel() // seq_len
    logger.info(
        "Evaluating %d windows of %d tokens each (%d total tokens)",
        n_samples,
        seq_len,
        test_ids.numel(),
    )

    model.eval()
    neg_log_likelihoods = []
    loss_fn = nn.CrossEntropyLoss()

    for i in tqdm(range(n_samples), desc="WikiText-2 perplexity"):
        batch = test_ids[:, i * seq_len : (i + 1) * seq_len].to(model.device)
        with torch.no_grad():
            logits = model(batch).logits

        # Shift so that tokens < n predict n
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = test_ids[:, i * seq_len : (i + 1) * seq_len][:, 1:]
        loss = loss_fn(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        neg_log_likelihoods.append(loss.float() * seq_len)

    ppl = torch.exp(torch.stack(neg_log_likelihoods).sum() / (n_samples * seq_len))
    ppl_value = ppl.item()
    logger.info("WikiText-2 perplexity: %.4f", ppl_value)

    return {"ppl": ppl_value}

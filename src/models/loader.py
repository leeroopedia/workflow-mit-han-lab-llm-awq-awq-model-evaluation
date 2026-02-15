"""
Model loading and construction for AWQ evaluation.

Supports two loading paths:
  1. Load a base FP16 model, apply AWQ search results, then quantize.
  2. Load a pre-quantized checkpoint directly into WQLinear modules.

Both paths dispatch the model across available GPUs via ``accelerate``.
"""

import logging
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from accelerate import (
    dispatch_model,
    init_empty_weights,
    infer_auto_device_map,
    load_checkpoint_in_model,
)
from accelerate.utils.modeling import get_balanced_memory
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from ..quantization.awq_transforms import apply_awq
from ..quantization.quantizer import (
    pseudo_quantize_model_weight,
    real_quantize_model_weight,
)
from ..utils.device import simple_dispatch_model

logger = logging.getLogger(__name__)

# Decoder layer class names used to prevent splitting across devices.
NO_SPLIT_CLASSES = [
    "OPTDecoderLayer",
    "LlamaDecoderLayer",
    "BloomBlock",
    "MPTBlock",
    "DecoderLayer",
]


def build_model_and_tokenizer(
    model_path: str,
    dtype: str = "float16",
    w_bit: Optional[int] = None,
    q_config: Optional[Dict] = None,
    q_backend: str = "fake",
    load_awq: Optional[str] = None,
    load_quant: Optional[str] = None,
    max_memory: Optional[Dict] = None,
) -> Tuple[nn.Module, AutoTokenizer]:
    """Build (or load) a model ready for evaluation.

    Args:
        model_path: HuggingFace model identifier or local path.
        dtype: Weight data-type — ``"float16"`` or ``"bfloat16"``.
        w_bit: Target quantization bit-width (e.g. 4). ``None`` keeps FP16.
        q_config: Quantization configuration dict with keys
            ``"zero_point"`` (bool) and ``"q_group_size"`` (int).
        q_backend: ``"fake"`` for pseudo-quantization, ``"real"`` for packed INT4.
        load_awq: Path to pre-computed AWQ search results (``.pt`` file).
        load_quant: Path to a pre-quantized checkpoint (``.pt`` file).
        max_memory: Optional per-device memory budget mapping, e.g.
            ``{0: "10GiB", "cpu": "30GiB"}``.

    Returns:
        A tuple of ``(model, tokenizer)`` with the model dispatched on GPU(s).
    """
    torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path not found: {model_path}")

    logger.info("Building model from %s (dtype=%s)", model_path, dtype)

    # --- Load config and tokenizer -------------------------------------------
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config.use_cache = False

    if "mpt" in config.__class__.__name__.lower():
        tokenizer = AutoTokenizer.from_pretrained(
            config.tokenizer_name, trust_remote_code=True
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, use_fast=False, trust_remote_code=True
        )

    max_memory = max_memory or {}

    # --- Path A: load a pre-quantized checkpoint directly --------------------
    if load_quant:
        logger.info("Loading pre-quantized checkpoint from %s", load_quant)
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(
                config=config, torch_dtype=torch_dtype, trust_remote_code=True
            )

        real_quantize_model_weight(
            model, w_bit=w_bit, q_config=q_config, init_only=True
        )
        model.tie_weights()

        kwargs = {"max_memory": max_memory} if max_memory else {}
        device_map = infer_auto_device_map(
            model, no_split_module_classes=NO_SPLIT_CLASSES, **kwargs
        )

        load_checkpoint_in_model(
            model,
            checkpoint=load_quant,
            device_map=device_map,
            offload_state_dict=True,
        )
        model = simple_dispatch_model(model, device_map=device_map)
        model.eval()

        return model, tokenizer

    # --- Path B: FP16 → optional AWQ → quantize → dispatch -------------------
    kwargs = {"torch_dtype": torch_dtype, "low_cpu_mem_usage": True}
    model = AutoModelForCausalLM.from_pretrained(
        model_path, config=config, trust_remote_code=True, **kwargs
    )
    model.eval()

    # Apply pre-computed AWQ search results (scales + clips)
    if load_awq:
        logger.info("Applying AWQ search results from %s", load_awq)
        awq_results = torch.load(load_awq, map_location="cpu")
        apply_awq(model, awq_results)

    # Apply weight quantization
    if w_bit is not None:
        if q_backend == "fake":
            logger.info("Applying pseudo (fake) quantization at %d bits", w_bit)
            pseudo_quantize_model_weight(model, w_bit=w_bit, q_config=q_config)
        elif q_backend == "real":
            logger.info("Applying real quantization at %d bits", w_bit)
            real_quantize_model_weight(model, w_bit=w_bit, q_config=q_config)
        else:
            raise ValueError(f"Unknown q_backend: {q_backend!r}")

    # Dispatch across available GPUs
    balanced_memory = get_balanced_memory(
        model, max_memory if max_memory else None
    )
    device_map = infer_auto_device_map(
        model,
        no_split_module_classes=NO_SPLIT_CLASSES,
        max_memory=balanced_memory,
    )
    model = dispatch_model(model, device_map=device_map)

    return model, tokenizer

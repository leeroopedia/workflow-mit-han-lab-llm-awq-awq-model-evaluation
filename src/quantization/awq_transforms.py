"""
Apply pre-computed AWQ scaling and clipping transforms to a model.

These transforms are the output of the AWQ search process (``run_awq``).
They modify model weights in-place so that subsequent quantization
incurs minimal accuracy loss.
"""

import logging
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Layer-block extraction (mirrors the AWQ source)
# ---------------------------------------------------------------------------

def get_blocks(model: nn.Module) -> nn.ModuleList:
    """Return the list of transformer decoder layers from *model*."""
    cls_name = model.__class__.__name__
    if cls_name in ("LlamaForCausalLM", "Qwen2ForCausalLM"):
        return model.model.layers
    elif hasattr(model, "model") and hasattr(model.model, "decoder"):
        return model.model.decoder.layers  # OPT
    elif hasattr(model, "transformer"):
        # Bloom / MPT / Falcon / BigCode
        if hasattr(model.transformer, "h"):
            return model.transformer.h
        elif hasattr(model.transformer, "blocks"):
            return model.transformer.blocks
    elif hasattr(model, "gpt_neox"):
        return model.gpt_neox.layers
    raise NotImplementedError(
        f"Cannot extract decoder blocks from {type(model).__name__}"
    )


def get_named_linears(module: nn.Module) -> Dict[str, nn.Linear]:
    """Return a mapping of ``name -> nn.Linear`` for all linears in *module*."""
    return {
        name: m for name, m in module.named_modules() if isinstance(m, nn.Linear)
    }


# ---------------------------------------------------------------------------
# Scale / clip application
# ---------------------------------------------------------------------------

def _get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    """Retrieve a sub-module by its dot-separated *name*."""
    parts = name.split(".")
    module = model
    for part in parts:
        module = getattr(module, part)
    return module


def _set_module_by_name(model: nn.Module, name: str, new_module: nn.Module) -> None:
    """Replace a sub-module by its dot-separated *name*."""
    parts = name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


@torch.no_grad()
def apply_scale(
    model: nn.Module,
    scale_list: List[Tuple[str, List[str], torch.Tensor]],
) -> None:
    """Apply AWQ scaling factors to model weights in-place.

    Args:
        model: The HuggingFace model.
        scale_list: List of ``(prev_op_name, [layer_names], scales)`` tuples
            produced by the AWQ search.
    """
    for prev_op_name, layer_names, scales in scale_list:
        prev_op = _get_module_by_name(model, prev_op_name)
        layers = [_get_module_by_name(model, name) for name in layer_names]

        scales = scales.to(prev_op.weight.device)

        # Scale the previous operation's output dimension
        if isinstance(prev_op, nn.Linear):
            prev_op.weight.mul_(scales.view(1, -1))
            if prev_op.bias is not None:
                prev_op.bias.mul_(scales.view(-1))
        elif isinstance(prev_op, nn.LayerNorm) or "rmsnorm" in type(prev_op).__name__.lower():
            prev_op.weight.mul_(scales.view(-1))
            if hasattr(prev_op, "bias") and prev_op.bias is not None:
                prev_op.bias.mul_(scales.view(-1))

        # Inversely scale the consuming layers' input dimension
        for layer in layers:
            layer.weight.div_(scales.view(1, -1))


@torch.no_grad()
def apply_clip(
    model: nn.Module,
    clip_list: List[Tuple[str, torch.Tensor]],
) -> None:
    """Apply AWQ weight-clipping bounds to model weights in-place.

    Args:
        model: The HuggingFace model.
        clip_list: List of ``(layer_name, max_val)`` tuples from the AWQ search.
    """
    for name, max_val in clip_list:
        layer = _get_module_by_name(model, name)
        max_val = max_val.to(layer.weight.device)
        layer.weight.data.clamp_(min=-max_val, max=max_val)


def apply_awq(model: nn.Module, awq_results: Dict[str, Any]) -> None:
    """Apply both AWQ scaling and clipping transforms.

    Args:
        model: HuggingFace CausalLM model.
        awq_results: Dict with ``"scale"`` and ``"clip"`` keys, as returned
            by ``run_awq`` and saved via ``torch.save``.
    """
    logger.info("Applying AWQ scale transforms (%d entries)", len(awq_results["scale"]))
    apply_scale(model, awq_results["scale"])
    logger.info("Applying AWQ clip transforms (%d entries)", len(awq_results["clip"]))
    apply_clip(model, awq_results["clip"])

"""
Weight quantization routines — pseudo (fake) and real (packed INT4).

* **Pseudo quantization** rounds weights to INT4 precision but keeps them
  stored as FP16 tensors.  This is faster to evaluate and does not require
  custom CUDA kernels.
* **Real quantization** packs weights into ``WQLinear`` modules with INT4
  storage.  This reflects actual deployment accuracy.
"""

import gc
import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tensor-level pseudo quantization
# ---------------------------------------------------------------------------

def pseudo_quantize_tensor(
    w: torch.Tensor,
    n_bit: int = 8,
    zero_point: bool = True,
    q_group_size: int = -1,
    inplace: bool = False,
    get_scale_zp: bool = False,
) -> torch.Tensor:
    """Simulate INT quantization on *w* while keeping it as a float tensor.

    Args:
        w: Weight tensor (2-D or higher with last dim divisible by *q_group_size*).
        n_bit: Quantization bit-width.
        zero_point: Whether to use asymmetric (zero-point) quantization.
        q_group_size: Per-group quantization size. ``-1`` disables grouping.
        inplace: If ``True``, modify *w* in-place.
        get_scale_zp: If ``True``, also return computed scales and zeros.

    Returns:
        The pseudo-quantized tensor (and optionally scales/zeros).
    """
    org_w_shape = w.shape
    if q_group_size > 0:
        assert org_w_shape[-1] % q_group_size == 0
        w = w.reshape(-1, q_group_size)
    assert w.dim() == 2

    if zero_point:
        max_val = w.amax(dim=1, keepdim=True)
        min_val = w.amin(dim=1, keepdim=True)
        max_int = 2**n_bit - 1
        min_int = 0
        scales = (max_val - min_val).clamp(min=1e-5) / max_int
        zeros = (-torch.round(min_val / scales)).clamp_(min_int, max_int)
    else:
        max_val = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-5)
        max_int = 2 ** (n_bit - 1) - 1
        min_int = -(2 ** (n_bit - 1))
        scales = max_val / max_int
        zeros = torch.zeros_like(scales)

    if inplace:
        (
            (w.div_(scales).round_().add_(zeros)).clamp_(min_int, max_int).sub_(zeros)
        ).mul_(scales)
    else:
        w = (
            torch.clamp(torch.round(w / scales) + zeros, min_int, max_int) - zeros
        ) * scales

    w = w.reshape(org_w_shape)

    if get_scale_zp:
        return w, scales.view(w.shape[0], -1), zeros.view(w.shape[0], -1)
    return w


# ---------------------------------------------------------------------------
# Helpers imported lazily to avoid circular deps
# ---------------------------------------------------------------------------

def _get_blocks(model: nn.Module):
    from .awq_transforms import get_blocks
    return get_blocks(model)


def _get_named_linears(module: nn.Module):
    from .awq_transforms import get_named_linears
    return get_named_linears(module)


def _set_op_by_name(module: nn.Module, name: str, new_op: nn.Module) -> None:
    parts = name.split(".")
    parent = module
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_op)


# ---------------------------------------------------------------------------
# Model-level quantization
# ---------------------------------------------------------------------------

@torch.no_grad()
def pseudo_quantize_model_weight(
    model: nn.Module,
    w_bit: int,
    q_config: Dict,
) -> None:
    """Apply pseudo (fake) quantization to every linear layer in *model*.

    Weights are rounded to *w_bit* precision but remain FP16 tensors.

    Args:
        model: HuggingFace CausalLM model.
        w_bit: Target bit-width (e.g. 4).
        q_config: Dict with ``"zero_point"`` (bool) and ``"q_group_size"`` (int).
    """
    layers = _get_blocks(model)
    for i in tqdm(range(len(layers)), desc="Pseudo weight quantization"):
        named_linears = _get_named_linears(layers[i])
        for name, linear in named_linears.items():
            linear.cuda()
            linear.weight.data = pseudo_quantize_tensor(
                linear.weight.data, n_bit=w_bit, **q_config
            )
            linear.cpu()


@torch.no_grad()
def real_quantize_model_weight(
    model: nn.Module,
    w_bit: int,
    q_config: Dict,
    init_only: bool = False,
) -> None:
    """Replace linear layers with packed INT4 ``WQLinear`` modules.

    Args:
        model: HuggingFace CausalLM model.
        w_bit: Target bit-width (e.g. 4).
        q_config: Dict with ``"zero_point"`` (bool) and ``"q_group_size"`` (int).
        init_only: If ``True``, create ``WQLinear`` shells without actually
            quantizing weights (used when loading a pre-quantized checkpoint).
    """
    try:
        from awq.quantize.qmodule import WQLinear
    except ImportError:
        raise ImportError(
            "Real quantization requires the `awq` package with CUDA kernels. "
            "Install with: pip install -e . (from the llm-awq repository)"
        )

    assert q_config["zero_point"], "Only zero-point quantization is supported."

    layers = _get_blocks(model)
    desc = "Real weight quantization" + (" (init only)" if init_only else "")
    for i in tqdm(range(len(layers)), desc=desc):
        layer = layers[i]
        named_linears = _get_named_linears(layer)

        for name, module in named_linears.items():
            if init_only:
                q_linear = WQLinear.from_linear(
                    module, w_bit, q_config["q_group_size"], True
                )
                q_linear.to(next(layer.parameters()).device)
                _set_op_by_name(layer, name, q_linear)
            else:
                module.cuda()
                module.weight.data, scales, zeros = pseudo_quantize_tensor(
                    module.weight.data,
                    n_bit=w_bit,
                    get_scale_zp=True,
                    **q_config,
                )
                q_linear = WQLinear.from_linear(
                    module, w_bit, q_config["q_group_size"], False, scales, zeros
                )
                module.cpu()
                q_linear.to(next(layer.parameters()).device)
                _set_op_by_name(layer, name, q_linear)
                torch.cuda.empty_cache()
                gc.collect()

    torch.cuda.empty_cache()
    gc.collect()

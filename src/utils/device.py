"""
Device management utilities for multi-GPU model dispatch.
"""

import torch
import torch.nn as nn
import accelerate
from accelerate.hooks import AlignDevicesHook, add_hook_to_module


def _get_module_by_name_suffix(model: nn.Module, module_name: str) -> nn.Module:
    """Find a sub-module whose full name ends with *module_name*."""
    for name, module in model.named_modules():
        if name.endswith(module_name):
            return module
    raise ValueError(f"Module ending with '{module_name}' not found in model")


def simple_dispatch_model(model: nn.Module, device_map: dict) -> nn.Module:
    """Dispatch *model* across devices using CPU offloading hooks.

    This is a lightweight alternative to ``accelerate.dispatch_model`` that
    supports CPU-offloaded modules via sequential hooks, ensuring that at most
    one offloaded module is resident on GPU at a time.

    Args:
        model: The model to dispatch.
        device_map: Mapping of ``module_name -> device``.

    Returns:
        The dispatched model with ``hf_device_map`` attribute set.
    """
    if "" in device_map:
        d = device_map[""]
        model = model.to(torch.device(d))
        model.hf_device_map = device_map
        return model

    tied_params = accelerate.utils.modeling.find_tied_parameters(model)

    if set(device_map.values()) <= {"cpu", "disk"}:
        main_device = "cpu"
    else:
        main_device = next(d for d in device_map.values() if d not in ("cpu", "disk"))

    cpu_offload_group = [(n, d) for n, d in device_map.items() if d == "cpu"]
    prev_hook = None
    for _idx, (n, _d) in enumerate(cpu_offload_group):
        m = _get_module_by_name_suffix(model, n)
        _, prev_hook = accelerate.cpu_offload_with_hook(
            m, execution_device=main_device, prev_module_hook=prev_hook
        )

    if len(cpu_offload_group) > 1:
        first_module = _get_module_by_name_suffix(model, cpu_offload_group[0][0])
        first_module._hf_hook.prev_module_hook = prev_hook

    for n, d in device_map.items():
        if d != "cpu":
            m = _get_module_by_name_suffix(model, n)
            hook = AlignDevicesHook(
                torch.device(d), io_same_device=True, place_submodules=True
            )
            add_hook_to_module(m, hook)

    accelerate.utils.modeling.retie_parameters(model, tied_params)
    model.hf_device_map = device_map

    return model

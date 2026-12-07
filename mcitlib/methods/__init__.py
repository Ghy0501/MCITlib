# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Continual-learning method plugin interfaces and lazy factory."""
from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace
from typing import Any

_CLASSES = {
    "pclr": ("pclr", "PCLRMethod"),
    "same": ("same", "SAMEMethod"),
    "sigma": ("sigma", "SiGMAMethod"),
    "octopus": ("octopus", "OctopusMethod"),
    "lora_ft": ("lora_ft", "LoraFTMethod"),
    "replay": ("replay", "ReplayMethod"),
    "dgg": ("dgg", "DGGMethod"),
    "moelora": ("moelora", "MoELoRAMethod"),
    "mrlora": ("mrlora", "MRLoRAMethod"),
    "olora": ("olora", "OLoRAMethod"),
    "clmoe": ("clmoe", "CLMoEMethod"),
    "disco": ("disco", "DISCOMethod"),
    "hide": ("hide", "HiDeMethod"),
    "smolora": ("smolora", "SMoLoRAMethod"),
    "modalprompt": ("modalprompt", "ModalPromptMethod"),
    "sefe": ("sefe", "SEFEMethod"),
    "keeplora": ("keeplora", "KeepLoRAMethod"),
}

# Pure-Python planning metadata for methods whose runtime plugin imports torch/peft.
# Methods that customize ``select_train_data`` (dgg, mrlora, replay) are pure Python
# and instantiated directly via ``create_method``.
_PLANNING_SPECS: dict[str, tuple[str, str | None]] = {
    "clmoe": ("moe", None),
    "disco": ("moe", "disco"),
    "hide": ("moe", "hide"),
    "keeplora": ("standard", "keeplora"),
    "lora_ft": ("standard", None),
    "modalprompt": ("standard", "modalprompt"),
    "moelora": ("moe", None),
    "octopus": ("standard", "octopus"),
    "olora": ("moe", None),
    "pclr": ("standard", None),
    "same": ("moe", None),
    "sefe": ("standard", "sefe"),
    "sigma": ("moe", None),
    "smolora": ("moe", None),
}


def _default_select_train_data(task: Any):
    if task.data is None:
        raise ValueError("task has no data source")
    return task.data


def planning_method(method_id: str, cfg: dict[str, Any] | None = None):
    """Return lightweight planning metadata without importing torch/peft/transformers."""
    if method_id in _PLANNING_SPECS:
        train_entry, model_override = _PLANNING_SPECS[method_id]
        return SimpleNamespace(
            id=method_id,
            train_entry=train_entry,
            model_override=model_override,
            select_train_data=_default_select_train_data,
        )
    return create_method(method_id, cfg)


def create_method(method_id: str, cfg: dict[str, Any] | None = None, ctx: Any = None):
    """Instantiate only the selected method, keeping optional imports isolated."""
    try:
        module_name, class_name = _CLASSES[method_id]
    except KeyError as error:
        raise ValueError(f"unknown method plugin: {method_id}") from error
    module = import_module(f".{module_name}", __name__)
    return getattr(module, class_name)(cfg, ctx)


__all__ = ["create_method", "planning_method"]

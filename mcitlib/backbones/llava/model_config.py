# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""NB-6 in-memory vision/text-tower and generation-config normalization."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

TEXT_MODEL_OVERRIDES = frozenset({"hide", "disco", "modalprompt"})


def resolve_local_vision_tower(vision_tower: str | None) -> str | None:
    """Resolve a Hub vision-tower identifier against MCITLIB_MODEL_ROOT when available locally."""
    if not vision_tower:
        return vision_tower
    raw = str(vision_tower)
    if os.path.exists(raw):
        return raw
    model_root = os.environ.get("MCITLIB_MODEL_ROOT")
    if model_root:
        name = Path(raw).name
        if name:
            candidate = Path(model_root).expanduser() / name
            if (candidate / "config.json").is_file():
                return str(candidate)
    return raw


def inject_vision_tower_config(config: Any, vision_tower: str | None = None) -> Any:
    """Normalize mm_vision_tower to a supplied or locally staged tower path without editing model files."""
    selected = vision_tower or getattr(config, "mm_vision_tower", None) or getattr(config, "vision_tower", None)
    if selected is not None:
        resolved = resolve_local_vision_tower(str(selected))
        config.mm_vision_tower = str(resolved)
    return config


def inject_text_tower_config(config: Any, text_tower: str | None = None, select_layer: int = -1) -> Any:
    """Inject the reference CLIP text settings without editing model files."""
    selected = text_tower or getattr(config, "mm_text_tower", None) or getattr(config, "mm_vision_tower", None)
    if selected is None:
        raise ValueError("a text_tower or mm_vision_tower path is required")
    resolved = resolve_local_vision_tower(str(selected))
    config.mm_text_tower = str(resolved)
    config.mm_text_select_layer = int(select_layer)
    return config


def normalize_generation_config(model: Any) -> Any:
    """Match the reference generation config by removing sampling defaults."""
    generation = getattr(model, "generation_config", None)
    if generation is not None:
        generation.__dict__.pop("temperature", None)
        generation.__dict__.pop("top_p", None)
    return model


def prepare_generation_config_for_save(model: Any) -> None:
    """Use neutral sampling parameters when saving a greedy model under Transformers 4.37."""
    generation = getattr(model, "generation_config", None)
    if getattr(generation, "do_sample", None) is False:
        generation.temperature = 1.0
        generation.top_p = 1.0

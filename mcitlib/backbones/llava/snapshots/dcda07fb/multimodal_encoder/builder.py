# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
import os
from .clip_encoder import CLIPVisionTower, CLIPVisionTowerS2


def build_vision_tower(vision_tower_cfg, **kwargs):
    from mcitlib.backbones.internvl.detect import is_intern_vit, vision_name

    if is_intern_vit(vision_name(vision_tower_cfg)):
        from mcitlib.backbones.internvl.vision_tower import build_intern_vision_tower

        return build_intern_vision_tower(vision_tower_cfg, **kwargs)
    from mcitlib.backbones.llava.model_config import resolve_local_vision_tower

    raw = getattr(vision_tower_cfg, 'mm_vision_tower', getattr(vision_tower_cfg, 'vision_tower', None))
    vision_tower = resolve_local_vision_tower(raw)
    if vision_tower and vision_tower != raw and hasattr(vision_tower_cfg, 'mm_vision_tower'):
        vision_tower_cfg.mm_vision_tower = vision_tower
    is_absolute_path_exists = os.path.exists(vision_tower)
    use_s2 = getattr(vision_tower_cfg, 's2', False)
    if is_absolute_path_exists or vision_tower.startswith("openai") or vision_tower.startswith("laion") or "ShareGPT4V" in vision_tower:
        if use_s2:
            return CLIPVisionTowerS2(vision_tower, args=vision_tower_cfg, **kwargs)
        else:
            return CLIPVisionTower(vision_tower, args=vision_tower_cfg, **kwargs)

    raise ValueError(f'Unknown vision tower: {vision_tower}')

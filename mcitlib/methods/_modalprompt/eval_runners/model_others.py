# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""ModalPrompt runner delegate backed by ``mcitlib.backbones.llava.eval_runners.coin.model_others``."""
from __future__ import annotations

import llava.model.builder as _llava_builder

from mcitlib.backbones.llava.eval_runners.coin import model_others as _base
from mcitlib.backbones.llava.eval_runners.coin._hooks import modalprompt_hooks

HOOKS = modalprompt_hooks(text_tower_default="CLIP", others=True)


def _active_loader():
    return globals().get("load_pretrained_model") or _llava_builder.load_pretrained_model


def __getattr__(name: str):
    if name == "load_pretrained_model":
        return _llava_builder.load_pretrained_model
    raise AttributeError(name)


def build_parser():
    return _base.build_parser(HOOKS)


def eval_model(args) -> None:
    _base.eval_model(args, HOOKS, loader=_active_loader())


if __name__ == "__main__":
    _base.run(HOOKS, loader=_active_loader())

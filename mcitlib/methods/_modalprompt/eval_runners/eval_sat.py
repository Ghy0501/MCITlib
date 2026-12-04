# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""ModalPrompt evaluation delegate backed by ``mcitlib.backbones.llava.eval_runners.coin.eval_sat``."""
from __future__ import annotations

import runpy

from mcitlib.backbones.llava.eval_runners.coin.eval_sat import *  # noqa: F401, F403

TARGET_MODULE = "mcitlib.backbones.llava.eval_runners.coin.eval_sat"

if __name__ == "__main__":
    runpy.run_module(TARGET_MODULE, run_name="__main__")

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""ModalPrompt evaluation delegate backed by ``mcitlib.backbones.llava.eval_runners.coin.convert_result_to_submission``."""
from __future__ import annotations

import runpy

from mcitlib.backbones.llava.eval_runners.coin.convert_result_to_submission import *  # noqa: F401, F403

TARGET_MODULE = "mcitlib.backbones.llava.eval_runners.coin.convert_result_to_submission"

if __name__ == "__main__":
    runpy.run_module(TARGET_MODULE, run_name="__main__")

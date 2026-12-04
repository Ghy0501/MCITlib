# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""CL-MoE Dual-Router (RMoE) and Dynamic Momentum (MMoE) runtime utilities."""
from __future__ import annotations

from .state import (
    CLMOE_STATE_FILENAME,
    DEFAULT_BETA,
    DEFAULT_GAMMA,
    DEFAULT_TOP_K,
    CLMoEInferenceRouter,
    CLMoETracker,
    apply_momentum_to_model,
    build_next_state,
    compute_momentum_weights,
    load_adapter_state_dict,
    load_clmoe_state,
    momentum_merge_state_dict,
    save_clmoe_artifacts,
)

__all__ = [
    "CLMOE_STATE_FILENAME",
    "DEFAULT_BETA",
    "DEFAULT_GAMMA",
    "DEFAULT_TOP_K",
    "CLMoEInferenceRouter",
    "CLMoETracker",
    "apply_momentum_to_model",
    "build_next_state",
    "compute_momentum_weights",
    "load_adapter_state_dict",
    "load_clmoe_state",
    "momentum_merge_state_dict",
    "save_clmoe_artifacts",
]

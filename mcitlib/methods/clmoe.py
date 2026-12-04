# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""CL-MoE method plugin with Dual-Router (RMoE) tracking and Dynamic Momentum (MMoE) merging."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config.schema import DataSource, TaskSpec
from ..tuners._peft_registry import tuner_model_context
from ..tuners.variants.clmoe import MCITClMoELoraConfig, MCITClMoELoraModel
from ..utils.router_stats import RouterStats
from ._clmoe.state import (
    DEFAULT_BETA,
    DEFAULT_GAMMA,
    DEFAULT_TOP_K,
    CLMoETracker,
    _is_rank_zero,
    apply_momentum_to_model,
    build_next_state,
    load_adapter_state_dict,
    load_clmoe_state,
    save_clmoe_artifacts,
)
from .base import ContinualMethod


class CLMoEMethod(ContinualMethod):
    id = "clmoe"
    aliases = ("CL-MoE", "cl-moe")
    train_entry = "moe"

    def __init__(self, cfg: dict[str, Any] | None = None, ctx: Any = None):
        self.cfg = cfg or {}
        task_id = ctx.task_id if ctx is not None and ctx.task_id is not None else self.cfg.get("task_id", 0)
        output_dir = self.cfg.get("output_dir") or self.cfg.get("diagnostics_dir")
        if output_dir is None and ctx is not None and getattr(ctx, "output_dir", None) is not None:
            output_dir = ctx.output_dir
        self.output_dir: Path | None = Path(output_dir) if output_dir is not None else None
        self._previous_checkpoint: Path | None = None
        self.last_state: dict[str, Any] | None = None
        self.last_summary: dict[str, Any] | None = None
        self.last_momentum_weights: list[float] | None = None

        diagnostics = self.cfg.get("diagnostics", {})
        self.router_stats = RouterStats(
            task_id=int(task_id),
            output_dir=Path(output_dir or "."),
            enabled=bool(diagnostics.get("router_stats", False)),
        )
        self.tracker = CLMoETracker(
            task_id=int(task_id),
            expert_num=int(self.cfg.get("expert_num", 4)),
            top_k=int(self.cfg.get("clmoe_top_k", DEFAULT_TOP_K)),
            gamma=float(self.cfg.get("clmoe_gamma", DEFAULT_GAMMA)),
            beta=float(self.cfg.get("clmoe_beta", DEFAULT_BETA)),
        )

    def select_train_data(self, task: TaskSpec) -> DataSource:
        if task.data is None:
            raise ValueError("task has no data source")
        return task.data

    def build_trainable(self, model: Any, backbone: Any) -> Any:
        from peft import get_peft_model

        config = MCITClMoELoraConfig(
            r=self.cfg.get("r", 16),
            lora_alpha=self.cfg.get("lora_alpha", 32),
            target_modules=self.cfg.get("target_modules"),
            lora_dropout=self.cfg.get("lora_dropout", 0.05),
            bias=self.cfg.get("bias", "none"),
            task_type="CAUSAL_LM",
            task_embedding_dim=self.cfg.get("task_embedding_dim", 64),
            expert_num=self.cfg.get("expert_num", 4),
        )
        config._mcit_router_stats = self.router_stats
        config._mcit_clmoe_tracker = self.tracker
        with tuner_model_context("MOE_LORA_CLMoE", MCITClMoELoraModel, MCITClMoELoraConfig):
            return get_peft_model(model, config)

    def before_task(self, ctx: Any) -> list:
        self.router_stats.task_id = int(ctx.task_id)
        self.tracker.task_id = int(ctx.task_id)
        if getattr(ctx, "output_dir", None) is not None:
            self.output_dir = Path(ctx.output_dir)
            self.router_stats.output_dir = self.output_dir
        return []

    def load_previous(self, model: Any, prev: Path) -> Any:
        self._previous_checkpoint = Path(prev)
        return model

    def finish_task(self, model: Any) -> dict[str, Any]:
        """Synchronize RMoE statistics, apply MMoE momentum merge, and persist state."""
        self.tracker.sync_distributed()
        summary = self.tracker.summarize()
        prev_state = load_clmoe_state(self._previous_checkpoint)
        next_state, momentum_weights = build_next_state(
            prev_state,
            summary,
            task_id=self.tracker.task_id,
            expert_num=self.tracker.expert_num,
            top_k=self.tracker.top_k,
            gamma=self.tracker.gamma,
            beta=self.tracker.beta,
        )
        updated_tensors = 0
        if self._previous_checkpoint is not None:
            prev_adapter = load_adapter_state_dict(self._previous_checkpoint)
            updated_tensors = apply_momentum_to_model(model, prev_adapter, momentum_weights)

        next_state["momentum_updated_tensors"] = int(updated_tensors)
        self.last_summary = summary
        self.last_state = next_state
        self.last_momentum_weights = momentum_weights

        if _is_rank_zero():
            if self.output_dir is not None:
                save_clmoe_artifacts(self.output_dir, next_state, summary)
            print(
                f"[CL-MoE] task={self.tracker.task_id} top_experts={next_state['current_experts']} "
                f"history={next_state['history_experts']} momentum={momentum_weights} "
                f"updated_tensors={updated_tensors}",
                flush=True,
            )
        return next_state

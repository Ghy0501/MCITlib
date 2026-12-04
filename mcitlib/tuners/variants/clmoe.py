# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""CL-MoE Dual-Router (RMoE) tuner with training statistics and task-level routing."""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from peft.utils import PeftType

from ...methods._clmoe.state import CLMoEInferenceRouter, load_clmoe_state
from ..mcit_expert_lora import MCITExpertLoraConfig, MCITExpertLoraLinear, MCITExpertLoraModel, transpose


@dataclass
class MCITClMoELoraConfig(MCITExpertLoraConfig):
    def __post_init__(self):
        self.peft_type = PeftType.MOE_LORA_CLMoE

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, subfolder=None, **kwargs):
        config = super().from_pretrained(pretrained_model_name_or_path, subfolder=subfolder, **kwargs)
        path = (
            os.path.join(pretrained_model_name_or_path, subfolder)
            if subfolder is not None
            else pretrained_model_name_or_path
        )
        state = load_clmoe_state(path)
        if state is not None:
            config._mcit_clmoe_state = state
        return config


class MCITClMoELoraLinear(MCITExpertLoraLinear):
    def __init__(
        self,
        *args,
        router_stats=None,
        clmoe_tracker=None,
        clmoe_router=None,
        is_anchor_layer: bool = False,
        **kwargs,
    ):
        self.router_stats = router_stats
        self.clmoe_tracker = clmoe_tracker
        self.clmoe_router = clmoe_router
        self.is_anchor_layer = bool(is_anchor_layer)
        self.noisy_gating = True
        self.topk = 2
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor, **kwargs):
        previous_dtype = x.dtype
        if self.active_adapter not in self.lora_A.keys():
            return F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        if self.disable_adapters:
            if self.r[self.active_adapter] > 0 and self.merged:
                self.unmerge()
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        elif self.r[self.active_adapter] > 0:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
            x = x.to(self.lora_A[self.active_adapter].loraA[0].weight.dtype)
            if not self.training and self.clmoe_router is not None and self.is_anchor_layer:
                self.clmoe_router.observe_anchor(x)
            self.lora_router = self.lora_router.to(x.device)
            router = self.lora_router[self.active_adapter](x)
            router = torch.softmax(router, dim=-1)
            if self.training and self.clmoe_tracker is not None:
                if self.is_anchor_layer:
                    self.clmoe_tracker.record_anchor(x)
                self.clmoe_tracker.record_router(router)
            elif not self.training and self.clmoe_router is not None:
                router = self.clmoe_router.blend(router)
            if self.router_stats is not None:
                self.router_stats.record(router)
            for i in range(self.expert_num):
                result += (
                    self.lora_B[self.active_adapter].loraB[i](
                        self.lora_A[self.active_adapter].loraA[i](self.lora_dropout[self.active_adapter](x)),
                    )
                    * self.scaling[self.active_adapter]
                    * router[..., i].unsqueeze(-1)
                )
        else:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        return result.to(previous_dtype)


class MCITClMoELoraModel(MCITExpertLoraModel):
    def _extra_module_kwargs(self, lora_config):
        if getattr(self, "_clmoe_router", None) is None:
            state = getattr(lora_config, "_mcit_clmoe_state", None)
            if state is not None:
                self._clmoe_router = CLMoEInferenceRouter.from_state(state)
        is_anchor = not getattr(self, "_clmoe_anchor_assigned", False)
        if is_anchor:
            self._clmoe_anchor_assigned = True
        return {
            "router_stats": getattr(lora_config, "_mcit_router_stats", None),
            "clmoe_tracker": getattr(lora_config, "_mcit_clmoe_tracker", None),
            "clmoe_router": getattr(self, "_clmoe_router", None),
            "is_anchor_layer": is_anchor,
        }

    def _linear_class(self):
        return MCITClMoELoraLinear

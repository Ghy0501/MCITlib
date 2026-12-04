# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""O-LoRA orthogonal subspace training (with frozen history) and static merged inference."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.utils import PeftType

from ..mcit_expert_lora import (
    MCITExpertBankA,
    MCITExpertBankB,
    MCITExpertLoraConfig,
    MCITExpertLoraLayer,
    MCITExpertLoraLinear,
    MCITExpertLoraModel,
    transpose,
)


@dataclass
class MCITOrthogonalLoraConfig(MCITExpertLoraConfig):
    cur_task: int = field(default=4)

    def __post_init__(self):
        self.peft_type = PeftType.MOE_LORA_CoIN


class MCITOrthogonalBankA(MCITExpertBankA):
    def __init__(self, in_features, out_features, expert_num, cur_task, training):
        super().__init__(in_features, out_features, expert_num)
        self.cur_task = int(cur_task)
        self.train(bool(training))

    def forward(self, x, cur_task):
        if self.training:
            assert 0 <= self.cur_task < self.expert_num, "Invalid current_task value"
            return self.loraA[self.cur_task](x)
        weight = torch.cat([self.loraA[i].mlp.weight for i in range(cur_task + 1)], dim=0)
        return F.linear(x, weight.to(device=x.device, dtype=x.dtype))


class MCITOrthogonalBankB(MCITExpertBankB):
    def __init__(self, in_features, out_features, expert_num, cur_task, training):
        super().__init__(in_features, out_features, expert_num)
        self.cur_task = int(cur_task)
        self.train(bool(training))

    def forward(self, x, cur_task):
        if self.training:
            assert 0 <= self.cur_task < self.expert_num, "Invalid current_task value"
            return self.loraB[self.cur_task](x)
        weight = torch.cat([self.loraB[i].mlp.weight for i in range(cur_task + 1)], dim=1)
        return F.linear(x, weight.to(device=x.device, dtype=x.dtype))


class MCITOrthogonalLoraLayer(MCITExpertLoraLayer):
    def update_layer(self, adapter_name, r, lora_alpha, lora_dropout, init_lora_weights):
        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        self.lora_dropout.update(nn.ModuleDict({adapter_name: dropout}))
        if r > 0:
            self.lora_A.update(nn.ModuleDict({adapter_name: MCITOrthogonalBankA(
                self.in_features, r, self.expert_num, self.cur_task, self.training
            )}))
            self.lora_B.update(nn.ModuleDict({adapter_name: MCITOrthogonalBankB(
                r, self.out_features, self.expert_num, self.cur_task, self.training
            )}))
            self.scaling[adapter_name] = lora_alpha / r
        if init_lora_weights:
            self.reset_lora_parameters(adapter_name)
        self.to(self.weight.device)


class MCITOrthogonalLoraLinear(MCITExpertLoraLinear, MCITOrthogonalLoraLayer):
    def __init__(self, adapter_name, in_features, out_features, r=0, lora_alpha=1,
                 lora_dropout=0.0, fan_in_fan_out=False, train_signal=False, cur_task=0, **kwargs):
        self.cur_task = int(cur_task)
        super().__init__(adapter_name, in_features, out_features, r=r, lora_alpha=lora_alpha,
                         lora_dropout=lora_dropout, fan_in_fan_out=fan_in_fan_out, **kwargs)
        self.cur_task = int(cur_task)
        if not 0 <= self.cur_task < self.expert_num:
            raise ValueError(f"O-LoRA cur_task={self.cur_task} out of range for expert_num={self.expert_num}")
        self.train(bool(train_signal))

    def freeze_inactive(self) -> None:
        """Freeze every historical/future expert slot and the unused router; train only cur_task."""
        adapter = self.active_adapter
        if adapter not in self.lora_A:
            return
        for i, (a_mod, b_mod) in enumerate(
            zip(self.lora_A[adapter].loraA, self.lora_B[adapter].loraB)
        ):
            active = (i == self.cur_task)
            for param in (*a_mod.parameters(), *b_mod.parameters()):
                param.requires_grad_(active)
        for param in self.lora_router.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def _summed_delta(self) -> torch.Tensor:
        adapter = self.active_adapter
        a_list = self.lora_A[adapter].loraA
        b_list = self.lora_B[adapter].loraB
        scale = float(self.scaling[adapter])
        delta = torch.zeros(
            (self.out_features, self.in_features),
            device=self.weight.device,
            dtype=torch.float32,
        )
        for i in range(self.cur_task + 1):
            a_w = a_list[i].mlp.weight.to(device=self.weight.device, dtype=torch.float32)
            b_w = b_list[i].mlp.weight.to(device=self.weight.device, dtype=torch.float32)
            delta.addmm_(b_w, a_w, alpha=scale)
        return transpose(delta, self.fan_in_fan_out).to(dtype=self.weight.dtype)

    @torch.no_grad()
    def merge(self):
        if self.active_adapter not in self.lora_A:
            return
        if self.merged:
            warnings.warn("Already merged. Nothing to do.")
            return
        if self.r[self.active_adapter] > 0:
            self.weight.data.add_(self._summed_delta())
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.active_adapter not in self.lora_A:
            return
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        if self.r[self.active_adapter] > 0:
            self.weight.data.sub_(self._summed_delta())
            self.merged = False

    def forward(self, x: torch.Tensor, **kwargs):
        previous_dtype = x.dtype
        adapter = self.active_adapter
        if adapter not in self.lora_A:
            return F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        if self.disable_adapters:
            if self.r[adapter] > 0 and self.merged:
                self.unmerge()
            return F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        if self.r[adapter] <= 0 or self.merged:
            return F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

        result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        lora_a = self.lora_A[adapter]
        lora_b = self.lora_B[adapter]
        scale = self.scaling[adapter]
        x_lora = x.to(lora_a.loraA[0].weight.dtype)
        if self.training:
            # Official O-LoRA (EMNLP 2023 Eq. 2): accumulate frozen historical tasks 0..t-1
            # alongside the trainable current task t so training matches summed inference.
            if self.cur_task > 0:
                a_hist = torch.cat([lora_a.loraA[i].mlp.weight for i in range(self.cur_task)], dim=0)
                b_hist = torch.cat([lora_b.loraB[i].mlp.weight for i in range(self.cur_task)], dim=1)
                result = result + F.linear(F.linear(x_lora, a_hist), b_hist) * scale
            dropped = self.lora_dropout[adapter](x_lora)
            a_cur = lora_a.loraA[self.cur_task](dropped)
            b_cur = lora_b.loraB[self.cur_task](a_cur)
            result = result + b_cur * scale
        else:
            # Unmerged eval fallback: zero CPU allocation, pure GPU F.linear over 0..cur_task.
            a_all = torch.cat([lora_a.loraA[i].mlp.weight for i in range(self.cur_task + 1)], dim=0)
            b_all = torch.cat([lora_b.loraB[i].mlp.weight for i in range(self.cur_task + 1)], dim=1)
            result = result + F.linear(F.linear(x_lora, a_all), b_all) * scale
        return result.to(previous_dtype)


class MCITOrthogonalLoraModel(MCITExpertLoraModel):
    def _extra_module_kwargs(self, lora_config):
        return {"cur_task": lora_config.cur_task, "train_signal": self.model.training}

    def _linear_class(self):
        return MCITOrthogonalLoraLinear

    def add_adapter(self, adapter_name, config=None):
        super().add_adapter(adapter_name, config)
        if not self.peft_config[adapter_name].inference_mode:
            for layer in self.model.modules():
                if isinstance(layer, MCITOrthogonalLoraLinear):
                    layer.freeze_inactive()

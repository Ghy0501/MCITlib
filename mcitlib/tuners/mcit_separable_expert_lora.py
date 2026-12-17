# -*- encoding: utf-8 -*-
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
# Source: MCITlib v3 LLaVA/SMoLoRA/CoIN/peft/tuners/smolora.py.
# here put the import lib
import importlib
import re
import warnings
import math
from dataclasses import dataclass, field
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from transformers.pytorch_utils import Conv1D
from transformers.modeling_outputs import CausalLMOutputWithPast
from typing import Optional, Tuple, Union, List
from peft.utils import (
    TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING,
    PeftType,
    _freeze_adapter,
    _get_submodules,
    transpose,
    ModulesToSaveWrapper,
)
from peft.tuners.lora import (
    LoraConfig,
    LoraLayer,
    LoraModel,
    mark_only_lora_as_trainable,
    Embedding,
    Conv2d,
)

from peft.import_utils import is_bnb_4bit_available, is_bnb_available

if is_bnb_available():
    import bitsandbytes as bnb
    from peft.tuners.lora import Linear8bitLt

if is_bnb_4bit_available():
    from peft.tuners.lora import Linear4bit

@dataclass
class MCITSeparableExpertLoraConfig(LoraConfig):
    """
    This is the configuration class to store the configuration of a [`~peft.SMOLORA`]
    """
    expert_num: int = field(default=4)
    ins_type: int = field(default=0)
    ins_emb: list = field(default=None)

    def __post_init__(self):
        self.peft_type = PeftType.SMOLORA


class MCITSeparableExpertLoraModel(LoraModel):
    """
    Create SMoLoRA (SMoLoRA based LoRA) model from a pretrained transformers model.
    """
    def __init__(self, model, config, adapter_name):
        nn.Module.__init__(self)
        self.model = model
        self.forward = self.model.forward
        self.peft_config = config
        self.add_adapter(adapter_name, self.peft_config[adapter_name])

    def add_adapter(self, adapter_name, config=None):
        if config is not None:  # get the lora config
            model_config = self.model.config.to_dict() if hasattr(self.model.config, "to_dict") else self.model.config
            config = self._prepare_smolora_config(config, model_config)   # load config
            self.peft_config[adapter_name] = config # subsititue the original config
        self._find_and_replace(adapter_name)
        if len(self.peft_config) > 1 and self.peft_config[adapter_name].bias != "none":
            raise ValueError(
                "SMoLoRAModel supports only 1 adapter with bias. When using multiple adapters, set bias to 'none' for all adapters."
            )

        mark_only_lora_as_trainable(self.model, self.peft_config[adapter_name].bias)
        if self.peft_config[adapter_name].inference_mode:
            _freeze_adapter(self.model, adapter_name)


    def _find_and_replace(self, adapter_name):
        """Replace the target `Linear` module with LoRA layer (Linear+LoRA)"""
        lora_config = self.peft_config[adapter_name]
        self._check_quantization_dependency()
        is_target_modules_in_base_model = False
        key_list = [key for key, _ in self.model.named_modules()]   # all module in raw model
        for key in key_list:
            if not self._check_target_module_exists(lora_config, key):
                continue

            is_target_modules_in_base_model = True
            parent, target, target_name = _get_submodules(self.model, key)

            if isinstance(target, LoraLayer) and isinstance(target, torch.nn.Conv2d):
                target.update_layer_conv2d(
                    adapter_name,
                    lora_config.r,
                    lora_config.lora_alpha,
                    lora_config.lora_dropout,
                    lora_config.init_lora_weights,
                )
            elif isinstance(target, LoraLayer) and isinstance(target, torch.nn.Embedding):
                target.update_layer_embedding(
                    adapter_name,
                    lora_config.r,
                    lora_config.lora_alpha,
                    lora_config.lora_dropout,
                    lora_config.init_lora_weights,
                )

            elif isinstance(target, LoraLayer):
                target.update_layer(
                    adapter_name,
                    lora_config.r,
                    lora_config.lora_alpha,
                    lora_config.lora_dropout,
                    lora_config.init_lora_weights,
                )
            else:
                new_module = self._create_new_module(lora_config, adapter_name, target)
                self._replace_module(parent, target_name, new_module, target)
        if not is_target_modules_in_base_model:
            raise ValueError(
                f"Target modules {lora_config.target_modules} not found in the base model. "
                f"Please check the target modules and try again."
            )

    def _create_new_module(self, lora_config, adapter_name, target):
        bias = hasattr(target, "bias") and target.bias is not None
        kwargs = {
            "r": lora_config.r,
            "lora_alpha": lora_config.lora_alpha,
            "lora_dropout": lora_config.lora_dropout,
            "fan_in_fan_out": lora_config.fan_in_fan_out,
            "init_lora_weights": lora_config.init_lora_weights,
            "expert_num": lora_config.expert_num,
            "ins_type": lora_config.ins_type,
            "ins_emb": lora_config.ins_emb,
        }
        loaded_in_4bit = getattr(self.model, "is_loaded_in_4bit", False)
        loaded_in_8bit = getattr(self.model, "is_loaded_in_8bit", False)

        if loaded_in_8bit and isinstance(target, bnb.nn.Linear8bitLt):
            eightbit_kwargs = kwargs.copy()
            eightbit_kwargs.update(
                {
                    "has_fp16_weights": target.state.has_fp16_weights,
                    "memory_efficient_backward": target.state.memory_efficient_backward,
                    "threshold": target.state.threshold,
                    "index": target.index,
                }
            )
            new_module = Linear8bitLt(
                adapter_name, target.in_features, target.out_features, bias=bias, **eightbit_kwargs
            )
        elif loaded_in_4bit and is_bnb_4bit_available() and isinstance(target, bnb.nn.Linear4bit):
            fourbit_kwargs = kwargs.copy()
            fourbit_kwargs.update(
                {
                    "compute_dtype": target.compute_dtype,
                    "compress_statistics": target.weight.compress_statistics,
                    "quant_type": target.weight.quant_type,
                }
            )
            new_module = Linear4bit(adapter_name, target.in_features, target.out_features, bias=bias, **fourbit_kwargs)
        elif isinstance(target, torch.nn.Embedding):
            embedding_kwargs = kwargs.copy()
            embedding_kwargs.pop("fan_in_fan_out", None)
            in_features, out_features = target.num_embeddings, target.embedding_dim
            new_module = Embedding(adapter_name, in_features, out_features, **embedding_kwargs)
        elif isinstance(target, torch.nn.Conv2d):
            out_channels, in_channels = target.weight.size()[:2]
            kernel_size = target.weight.size()[2:]
            stride = target.stride
            padding = target.padding
            new_module = Conv2d(adapter_name, in_channels, out_channels, kernel_size, stride, padding, **kwargs)
        else:
            if isinstance(target, torch.nn.Linear):
                in_features, out_features = target.in_features, target.out_features
                if kwargs["fan_in_fan_out"]:
                    warnings.warn(
                        "fan_in_fan_out is set to True but the target module is `torch.nn.Linear`. "
                        "Setting fan_in_fan_out to False."
                    )
                    kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = False
            elif isinstance(target, Conv1D):
                in_features, out_features = (
                    target.weight.ds_shape if hasattr(target.weight, "ds_shape") else target.weight.shape
                )
                kwargs["is_target_conv_1d_layer"] = True
                if not kwargs["fan_in_fan_out"]:
                    warnings.warn(
                        "fan_in_fan_out is set to False but the target module is `Conv1D`. "
                        "Setting fan_in_fan_out to True."
                    )
                    kwargs["fan_in_fan_out"] = lora_config.fan_in_fan_out = True
            else:
                raise ValueError(
                    f"Target module {target} is not supported. "
                    f"Currently, only `torch.nn.Linear` and `Conv1D` are supported."
                )
            new_module = MCITSeparableExpertLoraLinear(adapter_name, in_features, out_features, 
                                                    bias=bias, **kwargs)

        return new_module

    def __getattr__(self, name: str):
        """Forward missing attributes to the wrapped module."""
        try:
            return super().__getattr__(name)  # defer to nn.Module's logic
        except AttributeError:
            return getattr(self.model, name)


    @staticmethod
    def _prepare_smolora_config(peft_config, model_config):
        if peft_config.target_modules is None:
            if model_config["model_type"] not in TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING:
                raise ValueError("Please specify `target_modules` in `peft_config`")
            peft_config.target_modules = TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING[
                model_config["model_type"]
            ]
        if peft_config.inference_mode:
            peft_config.merge_weights = True
        return peft_config

    def _unload_and_optionally_merge(self, merge=True):
        if getattr(self.model, "is_loaded_in_8bit", False) or getattr(self.model, "is_loaded_in_4bit", False):
            raise ValueError("Cannot merge LORA layers when the model is loaded in 8-bit mode")

        key_list = [key for key, _ in self.model.named_modules() if "lora" not in key]
        for key in key_list:
            try:
                parent, target, target_name = _get_submodules(self.model, key)
            except AttributeError:
                continue
            if isinstance(target, LoraLayer):
                if isinstance(target, nn.Embedding):
                    new_module = torch.nn.Embedding(target.in_features, target.out_features)
                elif isinstance(target, nn.Conv2d):
                    new_module = torch.nn.Conv2d(
                        target.in_channels,
                        target.out_channels,
                        kernel_size=target.kernel_size,
                        stride=target.stride,
                        padding=target.padding,
                        dilation=target.dilation,
                    )
                else:
                    bias = target.bias is not None
                    if getattr(target, "is_target_conv_1d_layer", False):
                        new_module = Conv1D(target.out_features, target.in_features)
                    else:
                        new_module = torch.nn.Linear(target.in_features, target.out_features, bias=bias)
                if merge:
                    target.merge()
                # self._replace_module(parent, target_name, new_module, target)

            # save any additional trainable modules part of `modules_to_save`
            if isinstance(target, ModulesToSaveWrapper):
                setattr(parent, target_name, target.modules_to_save[target.active_adapter])

        return self.model

class MCITSeparableExpertLoraLayer(LoraLayer):

    def __init__(self, in_features: int, out_features: int, expert_num: int):
        
        super().__init__(in_features, out_features)
        self.expert_num = expert_num

    
    def update_layer(self, adapter_name, r, lora_alpha, lora_dropout, init_lora_weights):
        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        if lora_dropout > 0.0:
            lora_dropout_layer = nn.Dropout(p=lora_dropout)
        else:
            lora_dropout_layer = nn.Identity()

        self.lora_dropout.update(nn.ModuleDict({adapter_name: lora_dropout_layer}))
        # Actual trainable parameters
        if r > 0:
            self.lora_A.update(nn.ModuleDict({adapter_name: MCITSeparableExpertBankA(self.in_features, r, self.expert_num)}))
            self.lora_B.update(nn.ModuleDict({adapter_name: MCITSeparableExpertBankB(r, self.out_features, self.expert_num)}))
            self.scaling[adapter_name] = lora_alpha / r
        if init_lora_weights:
            self.reset_lora_parameters(adapter_name)
        self.to(self.weight.device)
    
    def reset_lora_parameters(self, adapter_name):
        if adapter_name in self.lora_A.keys():
            # initialize A the same way as the default for nn.Linear and B to zero
            for i in range(self.expert_num):
                nn.init.normal_(self.lora_A[adapter_name].loraA[i].mlp.weight, mean=0.0, std=0.01)
                nn.init.zeros_(self.lora_B[adapter_name].loraB[i].mlp.weight)

class MCITSeparableExpertLoraLinear(nn.Linear, MCITSeparableExpertLoraLayer):
    def __init__(
        self,
        adapter_name: str,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,  # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        **kwargs,
    ):
        init_lora_weights = kwargs.pop("init_lora_weights", True)
        self.expert_num = kwargs.pop("expert_num", True)
        self.ins_type = kwargs.pop("ins_type", True)                      
        self.ins_emb = kwargs.pop("ins_emb", True) 

        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        MCITSeparableExpertLoraLayer.__init__(self, in_features=in_features, 
                               out_features=out_features, 
                               expert_num=self.expert_num)
        

        self.lora_vu_gate = nn.ModuleDict({})
        self.lora_vu_gate.update(nn.ModuleDict({adapter_name: nn.Linear(self.in_features, (self.expert_num)//2, bias=False)}))

        self.lora_ins_gate = nn.ModuleDict({})
        self.lora_ins_gate.update(nn.ModuleDict({adapter_name: nn.Linear(384, (self.expert_num)//2, bias=False)}))
        self.lora_fc_A = nn.ModuleDict({})
        self.lora_fc_A.update(nn.ModuleDict({adapter_name: nn.Linear(self.out_features, 1, bias=False)}))
        self.lora_fc_B = nn.ModuleDict({})
        self.lora_fc_B.update(nn.ModuleDict({adapter_name: nn.Linear(self.out_features, 1, bias=False)}))

        # Freezing the pre-trained weight matrix 
        self.weight.requires_grad = False
        if self.ins_type > 0:
            for param in self.lora_vu_gate.parameters():
                param.requires_grad = False
        else:
            for param in self.lora_vu_gate.parameters():
                param.requires_grad = True
        if self.ins_type > 0:
            for param in self.lora_ins_gate.parameters():
                param.requires_grad = False
        else:
            for param in self.lora_ins_gate.parameters():
                param.requires_grad = True

        self.fan_in_fan_out = fan_in_fan_out
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

        nn.Linear.reset_parameters(self)
        self.update_layer(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights)
        self.active_adapter = adapter_name
        self._ins_emb_cache = None
        self._eval_fast_cache = None

    def train(self, mode: bool = True):
        if mode:
            self._eval_fast_cache = None
        return super().train(mode)

    def _get_ins_emb_tensor(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (id(self.ins_emb), device, dtype)
        cached = self._ins_emb_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        tensor = torch.as_tensor(self.ins_emb, device=device, dtype=dtype)
        self._ins_emb_cache = (key, tensor)
        return tensor

    def _get_eval_fast_cache(self, adapter: str, device: torch.device, dtype: torch.dtype):
        lora_a_bank = self.lora_A[adapter].loraA
        lora_b_bank = self.lora_B[adapter].loraB
        ins_gate = self.lora_ins_gate[adapter]
        if ins_gate.weight.device != device:
            ins_gate.to(device)
        key = (
            adapter,
            int(self.ins_type),
            id(self.ins_emb),
            device,
            dtype,
            sum(e.mlp.weight._version for e in lora_a_bank),
            sum(e.mlp.weight._version for e in lora_b_bank),
            ins_gate.weight._version,
        )
        cached = self._eval_fast_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        half = self.expert_num // 2
        vu_a = torch.stack([lora_a_bank[i].mlp.weight for i in range(half)], dim=0)
        vu_b = torch.stack([lora_b_bank[i].mlp.weight for i in range(half)], dim=0)
        current_ins_emb = self._get_ins_emb_tensor(device, dtype)
        if_router = ins_gate(current_ins_emb[self.ins_type])
        if_idx = int(torch.max(if_router, dim=-1).indices.item())
        if_a = lora_a_bank[half + if_idx].mlp.weight
        if_b = lora_b_bank[half + if_idx].mlp.weight
        payload = (vu_a, vu_b, if_a, if_b)
        self._eval_fast_cache = (key, payload)
        return payload



    def merge(self):
        if self.active_adapter not in self.lora_A.keys():
            return
        if self.merged:
            warnings.warn("Already merged. Nothing to do.")
            return
        if self.r[self.active_adapter] > 0:
            # for i in range(self.expert_num):
            #     lora_A_weights = self.lora_A[self.active_adapter].loraA[i].mlp.weight
            #     lora_B_weights = self.lora_B[self.active_adapter].loraB[i].mlp.weight
            #     self.weight.data += (
            #         transpose(
            #             lora_B_weights @ lora_A_weights,
            #             self.fan_in_fan_out,
            #         )
            #         * self.scaling[self.active_adapter]
            #     )
            self.merged = True

    def unmerge(self):
        if self.active_adapter not in self.lora_A.keys():
            return
        if not self.merged:
            warnings.warn("Already unmerged. Nothing to do.")
            return
        if self.r[self.active_adapter] > 0:
            # for i in range(self.expert_num):
            #     lora_A_weights = self.lora_A[self.active_adapter].loraA[i].mlp.weight
            #     lora_B_weights = self.lora_B[self.active_adapter].loraB[i].mlp.weight
            #     self.weight.data -= (
            #         transpose(
            #             lora_B_weights @ lora_A_weights,
            #             self.fan_in_fan_out,
            #         )
            #         * self.scaling[self.active_adapter]
            #     )
            self.merged = False
    


                


    def forward(self, x: torch.Tensor, **kwargs):
        previous_dtype = x.dtype

        if self.active_adapter not in self.lora_A.keys():   # No adapter, directly use linear
            return F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        if self.disable_adapters:   # No adapter
            if self.r[self.active_adapter] > 0 and self.merged: # merge the adapter to linear
                self.unmerge()
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        elif self.r[self.active_adapter] > 0 :   # general lora process
            adapter = self.active_adapter
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
            lora_dtype = self.lora_A[adapter].loraA[0].weight.dtype
            x = x.to(lora_dtype)

            #<---------------------------Seperable Mixture of LoRA------------------------------->
            vu_gate = self.lora_vu_gate[adapter]
            if vu_gate.weight.device != x.device:
                vu_gate.to(x.device)

            if not self.training and not torch.is_grad_enabled():
                vu_a, vu_b, if_a, if_b = self._get_eval_fast_cache(adapter, x.device, x.dtype)
                scale = self.scaling[adapter]
                x_emb = torch.mean(x, dim=1, keepdim=True)
                vu_router = vu_gate(x_emb)
                vu_indices = torch.max(vu_router, dim=-1).indices
                if x.size(0) == 1:
                    idx = vu_indices[0, 0]
                    vu_result = F.linear(F.linear(x, vu_a[idx]), vu_b[idx]) * scale
                else:
                    flat_idx = vu_indices.squeeze(1)
                    a_sel = vu_a.index_select(0, flat_idx)
                    b_sel = vu_b.index_select(0, flat_idx)
                    vu_result = torch.bmm(torch.bmm(x, a_sel.transpose(1, 2)), b_sel.transpose(1, 2)) * scale
                if_result = F.linear(F.linear(x, if_a), if_b) * scale
            else:
                ins_gate = self.lora_ins_gate[adapter]
                if ins_gate.weight.device != x.device:
                    ins_gate.to(x.device)
                current_ins_emb = self._get_ins_emb_tensor(x.device, x.dtype)

                # calculate vu_router
                x_emb = torch.mean(x, dim=1, keepdim=True)
                vu_router = vu_gate(x_emb)
                top1_vu_router = torch.zeros_like(vu_router)
                max_values, max_indices = torch.max(vu_router, dim=-1, keepdim=True)
                top1_vu_router.scatter_(-1, max_indices, 1.0)

                # calculate if_router
                if_router = ins_gate(current_ins_emb[self.ins_type])
                top1_if_router = torch.zeros_like(if_router)
                max_values, max_indices = torch.max(if_router, dim=-1, keepdim=True)
                top1_if_router.scatter_(-1, max_indices, 1.0)
                top1_if_router = top1_if_router.expand(top1_vu_router.size(0), -1)

                final_router = torch.cat((top1_vu_router, top1_if_router.unsqueeze(1)), dim=-1)
                self.final_router = final_router
                vu_result = 0.0
                if_result = 0.0
                dropped = self.lora_dropout[adapter](x)
                scale = self.scaling[adapter]
                for i in range(self.expert_num//2):
                    vu_result += ( # lora process
                        self.lora_B[adapter].loraB[i](
                            self.lora_A[adapter].loraA[i](dropped),
                        )
                        * scale
                        * final_router[:,:,i].unsqueeze(-1)
                    )

                for i in range(self.expert_num//2, self.expert_num):
                    if_result += ( # lora process
                        self.lora_B[adapter].loraB[i](
                            self.lora_A[adapter].loraA[i](dropped),
                        )
                        * scale
                        * final_router[:,:,i].unsqueeze(-1)
                    )

            score_A = self.lora_fc_A[adapter](vu_result)  # [B, n, 1]
            score_B = self.lora_fc_B[adapter](if_result)  # [B, n, 1]

            scores = torch.cat([score_A, score_B], dim=-1)  # [B, n, 2]
            attention_weights = F.softmax(scores, dim=-1)  # [B, n, 2]
            self.attention_weights = attention_weights

            alpha_A = attention_weights[:, :, 0].unsqueeze(-1)  # [B, n, 1]
            alpha_B = attention_weights[:, :, 1].unsqueeze(-1)  # [B, n, 1]

            A_weighted = alpha_A * vu_result  # [B, n, k]
            B_weighted = alpha_B * if_result  # [B, n, k]
            result = result + (A_weighted + B_weighted) # [B, n, k]

        else:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

        result = result.to(previous_dtype)

        return result
    


class MCITSeparableExpertBankA(nn.Module):
    '''SMoLoRA based LoRA block'''
    def __init__(self, in_features, out_features, expert_num) -> None:

        super().__init__()

        self.expert_num = expert_num
        self.in_features, self.out_features = in_features, out_features
        self.loraA = nn.ModuleList([])

        assert self.out_features % self.expert_num == 0  # lora rank should be divided by expert number
        self.r = self.out_features // self.expert_num
        
        for _ in range(self.expert_num):
            self.loraA.append(MCITSeparableExpert(self.in_features, self.r))

    def forward(self, x):
        '''input x is a vector, return output is a list'''
        outputs = []
        for i in range(self.expert_num):
            outputs.append(self.loraA[i](x))

        return outputs
    
class MCITSeparableExpertBankB(nn.Module):
    '''SMoLoRA based LoRA block'''
    def __init__(self, in_features, out_features, expert_num) -> None:

        super().__init__()

        self.expert_num = expert_num
        self.in_features, self.out_features = in_features, out_features
        self.loraB = nn.ModuleList([])

        assert self.in_features % self.expert_num == 0
        self.r = self.in_features // self.expert_num
        
        for _ in range(self.expert_num):
            self.loraB.append(MCITSeparableExpert(self.r, self.out_features))

    
    def forward(self, x):
        '''input x is a list, return output is also a list'''
        outputs = []
        for i in range(self.expert_num):
            outputs.append(self.loraB[i](x[i]))

        return outputs



class MCITSeparableExpert(nn.Module):

    def __init__(self, in_features, out_features):
        
        super().__init__()

        self.in_features, self.out_features = in_features, out_features
        self.mlp = nn.Linear(self.in_features, self.out_features, bias=False)
        self.weight = self.mlp.weight
    

    def forward(self, x):
        # LoRA A or B block
        y = self.mlp(x)

        return y



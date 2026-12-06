# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Shared method hook descriptors for parameterized LLaVA evaluation runners."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RunnerHooks:
    """Optional method-specific behavior plugged into canonical CoIN eval runners."""

    use_coin_model_name: bool | None = None
    add_args: Callable[[argparse.ArgumentParser], None] | None = None
    load_model: Callable[[Callable[..., Any], str, Any, str, argparse.Namespace], tuple[Any, ...]] | None = None
    post_load: Callable[[Any, argparse.Namespace], None] | None = None
    direct_decode: bool = False
    pass_instruction_ids: bool = False
    rgb_process_images: bool = False
    default_temperature: float | None = None


def resolve_model_name(
    model_path: str,
    *,
    hooks: RunnerHooks | None,
    default_use_coin: bool,
    coin_fn: Callable[[str], str],
    mm_fn: Callable[[str], str],
) -> str:
    use_coin = default_use_coin if (hooks is None or hooks.use_coin_model_name is None) else hooks.use_coin_model_name
    return coin_fn(model_path) if use_coin else mm_fn(model_path)


def decode_outputs(tokenizer: Any, input_ids: Any, output_ids: Any, *, hooks: RunnerHooks | None) -> str:
    if hooks is not None and hooks.direct_decode:
        return tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    input_token_len = input_ids.shape[1]
    n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
    if n_diff_input_output > 0:
        print(f"[Warning] {n_diff_input_output} output_ids are not the same as the input_ids")
    return tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()


def _add_disco_hide_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--text-tower", type=str)
    parser.add_argument("--num-task", type=int, default=0)


def _load_disco_hide_model(
    loader: Callable[..., Any],
    model_path: str,
    model_base: Any,
    model_name: str,
    args: argparse.Namespace,
) -> tuple[Any, ...]:
    return loader(model_path, model_base, model_name, num_task=args.num_task, text_tower=args.text_tower)


def _load_modalprompt_model(
    loader: Callable[..., Any],
    model_path: str,
    model_base: Any,
    model_name: str,
    args: argparse.Namespace,
) -> tuple[Any, ...]:
    return loader(
        model_path,
        model_base,
        model_name,
        args.prefix_len,
        args.cur_task,
        args.text_tower,
        args.num_tasks,
    )


def _add_smolora_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ins-type", type=int, default=0)


def _post_load_smolora(model: Any, args: argparse.Namespace) -> None:
    from mcitlib.tuners.mcit_separable_expert_lora import MCITSeparableExpertLoraLinear

    for _name, module in model.named_modules():
        if isinstance(module, MCITSeparableExpertLoraLinear):
            module.ins_type = args.ins_type
    print("ins_type", args.ins_type)


def modalprompt_hooks(*, text_tower_default: str | None = "CLIP", others: bool = False) -> RunnerHooks:
    def add_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--prefix-len", type=int, default=10)
        parser.add_argument("--cur-task", type=int, default=1)
        parser.add_argument("--num-tasks", type=int, default=10)
        if text_tower_default is None:
            parser.add_argument("--text-tower", type=str)
        else:
            parser.add_argument("--text-tower", type=str, default=text_tower_default)

    return RunnerHooks(
        use_coin_model_name=False,
        add_args=add_args,
        load_model=_load_modalprompt_model,
        default_temperature=0 if others else None,
    )


COIN_OCR_HOOKS = RunnerHooks(use_coin_model_name=True)

DISCO_HIDE_HOOKS = RunnerHooks(
    add_args=_add_disco_hide_args,
    load_model=_load_disco_hide_model,
)
DISCO_HIDE_OCR_HOOKS = RunnerHooks(
    use_coin_model_name=True,
    add_args=_add_disco_hide_args,
    load_model=_load_disco_hide_model,
)

T437_DIRECT_HOOKS = RunnerHooks(direct_decode=True)
T437_OCR_HOOKS = RunnerHooks(
    use_coin_model_name=True,
    direct_decode=True,
)
T437_OTHERS_HOOKS = RunnerHooks(
    direct_decode=True,
    rgb_process_images=True,
)

PCLR_HOOKS = RunnerHooks(pass_instruction_ids=True)

SMOLORA_HOOKS = RunnerHooks(
    add_args=_add_smolora_args,
    post_load=_post_load_smolora,
)
SMOLORA_OCR_HOOKS = RunnerHooks(
    use_coin_model_name=True,
    add_args=_add_smolora_args,
    post_load=_post_load_smolora,
)

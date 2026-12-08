# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Two-phase routed MR-LoRA inference for general image benchmarks (POPE/MME/MMBench/SEED)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import math
import os
from typing import Any

import pandas as pd
from PIL import Image
import shortuuid
import torch
from tqdm import tqdm

from llava.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import SeparatorStyle, conv_templates
from llava.mm_utils import (
    get_model_name_from_path,
    load_image_from_base64,
    process_images,
    tokenizer_image_token,
)
import llava.model.builder as _llava_builder
from llava.utils import disable_torch_init

from mcitlib.backbones.llava.eval_runners import GENERAL_IMAGE_MAX_NEW_TOKENS
from mcitlib.backbones.llava.eval_runners.coin._hooks import decode_outputs
from mcitlib.backbones.llava.eval_runners.general_model_vqa import _model_device
from mcitlib.backbones.llava.eval_runners.general_model_vqa_mmbench import all_options, get_options, is_none
from mcitlib.methods._mrlora.prompts import (
    ROUTER_LABEL_TO_TASK_ID,
    build_router_user_message,
    select_general_expert,
)


def split_list(lst: Any, n: int) -> list[Any]:
    """Split a list or DataFrame into n balanced chunks, allowing empty trailing chunks."""
    if n <= 0:
        raise ValueError(f"num_chunks must be positive, got {n}")
    total = len(lst)
    base, rem = divmod(total, n)
    chunks: list[Any] = []
    start = 0
    for idx in range(n):
        size = base + (1 if idx < rem else 0)
        if isinstance(lst, pd.DataFrame):
            chunks.append(lst.iloc[start : start + size])
        else:
            chunks.append(lst[start : start + size])
        start += size
    return chunks


def get_chunk(lst: Any, n: int, k: int) -> Any:
    if not (0 <= k < n):
        raise IndexError(f"chunk_idx {k} out of range for num_chunks={n}")
    chunks = split_list(lst, n)
    return chunks[k]


def _resolve_conv_mode(model_name: str, conv_mode: str) -> str:
    if "plain" in model_name and "finetune" not in model_name.lower() and "mmtag" not in conv_mode:
        return conv_mode + "_mmtag"
    return conv_mode


def _format_prompt(question: str, model_config: Any, conv_mode: str) -> tuple[str, str]:
    if getattr(model_config, "mm_use_im_start_end", False):
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + question
    else:
        qs = DEFAULT_IMAGE_TOKEN + "\n" + question
    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    return conv.get_prompt(), stop_str


def _load_vqa_samples(args: argparse.Namespace) -> list[dict[str, Any]]:
    with open(os.path.expanduser(args.question_file), "r", encoding="utf-8") as handle:
        questions = [json.loads(line) for line in handle if line.strip()]
    chunk = get_chunk(questions, args.num_chunks, args.chunk_idx)
    samples: list[dict[str, Any]] = []
    for line in chunk:
        samples.append({
            "question_id": line["question_id"],
            "cur_prompt": line["text"],
            "router_question": line["text"],
            "image_path": os.path.join(args.image_folder, line["image"]),
        })
    return samples


def _load_mmbench_samples(args: argparse.Namespace) -> list[dict[str, Any]]:
    questions = pd.read_table(os.path.expanduser(args.question_file))
    chunk = get_chunk(questions, args.num_chunks, args.chunk_idx)
    samples: list[dict[str, Any]] = []
    for _index, row in chunk.iterrows():
        options = get_options(row, all_options)
        cur_option_char = all_options[: len(options)]
        num_rounds = len(options) if args.all_rounds else 1
        for round_idx in range(num_rounds):
            question = row["question"]
            hint = row["hint"]
            if not is_none(hint):
                question = f"{hint}\n{question}"
            for option_char, option in zip(all_options[: len(options)], options):
                question = f"{question}\n{option_char}. {option}"
            raw_index = row["index"]
            question_id = raw_index.item() if hasattr(raw_index, "item") else raw_index
            samples.append({
                "question_id": question_id,
                "round_id": round_idx,
                "cur_prompt": question,
                "router_question": question,
                "options": list(options),
                "option_char": list(cur_option_char),
                "image_b64": row["image"],
            })
            options = options[1:] + options[:1]
            cur_option_char = cur_option_char[1:] + cur_option_char[:1]
    return samples


def _open_sample_image(sample: dict[str, Any], mode: str) -> Image.Image:
    if mode == "mmbench":
        return load_image_from_base64(sample["image_b64"]).convert("RGB")
    return Image.open(sample["image_path"]).convert("RGB")


def _generate_one(
    model: Any,
    tokenizer: Any,
    image_processor: Any,
    prompt: str,
    stop_str: str,
    image: Image.Image,
    *,
    temperature: float,
    top_p: float | None,
    num_beams: int,
    max_new_tokens: int,
    strip_stop: bool,
) -> str:
    device = _model_device(model)
    image_dtype = torch.float16 if device.type == "cuda" else torch.float32
    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0).to(device=device)
    image_tensor = process_images([image], image_processor, model.config)[0]
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor.unsqueeze(0).to(dtype=image_dtype, device=device),
            do_sample=True if temperature > 0 else False,
            temperature=temperature,
            top_p=top_p,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )
    outputs = decode_outputs(tokenizer, input_ids, output_ids, hooks=None)
    if strip_stop and stop_str and outputs.endswith(stop_str):
        outputs = outputs[: -len(stop_str)]
    return outputs.strip()


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def eval_model(args: argparse.Namespace) -> None:
    disable_torch_init()
    expert_paths_raw = json.loads(args.expert_paths)
    if not isinstance(expert_paths_raw, dict) or not expert_paths_raw:
        raise ValueError("--expert-paths must be a non-empty JSON object mapping task_id to checkpoint path")
    expert_paths = {int(key): os.path.expanduser(str(value)) for key, value in expert_paths_raw.items()}
    available_task_ids = sorted(expert_paths)

    samples = _load_mmbench_samples(args) if args.mode == "mmbench" else _load_vqa_samples(args)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)
    if not samples:
        with open(answers_file, "w", encoding="utf-8"):
            pass
        return

    # Phase 1: load router once and route every sample in this chunk.
    router_path = os.path.expanduser(args.router_path)
    router_name = get_model_name_from_path(router_path)
    router_conv_mode = _resolve_conv_mode(router_name, args.conv_mode)
    tokenizer, model, image_processor, _context_len = _llava_builder.load_pretrained_model(
        router_path, args.model_base, router_name
    )
    routing_decisions: list[tuple[int, str | None, str, str | None]] = []
    grouped: dict[int, list[int]] = defaultdict(list)
    for sample_idx, sample in enumerate(tqdm(samples, desc="MR-LoRA routing")):
        router_question = build_router_user_message(
            args.source_benchmark,
            sample["router_question"].replace("<image>", "").strip(),
        )
        prompt, stop_str = _format_prompt(router_question, model.config, router_conv_mode)
        image = _open_sample_image(sample, args.mode)
        router_raw = _generate_one(
            model,
            tokenizer,
            image_processor,
            prompt,
            stop_str,
            image,
            temperature=0.0,
            top_p=None,
            num_beams=1,
            max_new_tokens=args.router_max_new_tokens,
            strip_stop=True,
        )
        expert_id, label, fallback_reason = select_general_expert(
            args.source_benchmark, router_raw, available_task_ids
        )
        routing_decisions.append((expert_id, label, router_raw, fallback_reason))
        grouped[expert_id].append(sample_idx)
    del model, tokenizer, image_processor
    _release_cuda()

    # Phase 2: load each selected expert at most once and run its assigned samples.
    results: list[dict[str, Any] | None] = [None] * len(samples)
    for expert_id in sorted(grouped):
        exp_path = expert_paths[expert_id]
        exp_name = get_model_name_from_path(exp_path)
        exp_conv_mode = _resolve_conv_mode(exp_name, args.conv_mode)
        tokenizer, model, image_processor, _context_len = _llava_builder.load_pretrained_model(
            exp_path, args.model_base, exp_name
        )
        for sample_idx in tqdm(grouped[expert_id], desc=f"MR-LoRA expert task{expert_id}"):
            sample = samples[sample_idx]
            cur_prompt = sample["cur_prompt"]
            expert_question = cur_prompt
            if args.mode == "mmbench" and args.single_pred_prompt:
                suffix = "请直接回答选项字母。" if args.lang == "cn" else (
                    "Answer with the option's letter from the given choices directly."
                )
                expert_question = f"{expert_question}\n{suffix}"
            prompt, stop_str = _format_prompt(expert_question, model.config, exp_conv_mode)
            image = _open_sample_image(sample, args.mode)
            outputs = _generate_one(
                model,
                tokenizer,
                image_processor,
                prompt,
                stop_str,
                image,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                strip_stop=(args.mode == "mmbench"),
            )
            _eid, label, router_raw, fallback_reason = routing_decisions[sample_idx]
            metadata: dict[str, Any] = {
                "routed_expert": expert_id,
                "router_label": label,
                "router_raw": router_raw,
                "router_model": router_name,
                "expert_model": exp_name,
            }
            if fallback_reason is not None:
                metadata["router_fallback"] = fallback_reason
            ans_id = shortuuid.uuid()
            if args.mode == "mmbench":
                record = {
                    "question_id": sample["question_id"],
                    "round_id": sample["round_id"],
                    "prompt": cur_prompt,
                    "text": outputs,
                    "options": sample["options"],
                    "option_char": sample["option_char"],
                    "answer_id": ans_id,
                    "model_id": exp_name,
                    "metadata": metadata,
                }
            else:
                record = {
                    "question_id": sample["question_id"],
                    "prompt": cur_prompt,
                    "text": outputs,
                    "answer_id": ans_id,
                    "model_id": exp_name,
                    "metadata": metadata,
                }
            results[sample_idx] = record
        del model, tokenizer, image_processor
        _release_cuda()

    with open(answers_file, "w", encoding="utf-8") as ans_file:
        for record in results:
            assert record is not None
            ans_file.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("vqa", "mmbench"), required=True)
    parser.add_argument("--router-path", type=str, required=True)
    parser.add_argument("--expert-paths", type=str, required=True)
    parser.add_argument("--source-benchmark", choices=("ucit", "mllm_dcl", "mllm_acl"), required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--answers-file", type=str, required=True)
    parser.add_argument("--conv-mode", type=str, default="vicuna_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=GENERAL_IMAGE_MAX_NEW_TOKENS)
    parser.add_argument("--router-max-new-tokens", type=int, default=8)
    parser.add_argument("--all-rounds", action="store_true")
    parser.add_argument("--single-pred-prompt", action="store_true")
    parser.add_argument("--lang", type=str, default="en")
    return parser


if __name__ == "__main__":
    eval_model(build_parser().parse_args())

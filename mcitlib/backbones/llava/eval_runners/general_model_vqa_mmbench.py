# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
import argparse
import torch
import os
import json
import pandas as pd
from tqdm import tqdm
import shortuuid

from pathlib import Path
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
import llava.model.builder as _llava_builder
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, load_image_from_base64, get_model_name_from_path
from mcitlib.backbones.llava.eval_runners import GENERAL_IMAGE_MAX_NEW_TOKENS
from mcitlib.backbones.llava.eval_runners.coin._hooks import T437_OTHERS_HOOKS, decode_outputs
from mcitlib.backbones.llava.eval_runners.general_model_vqa import (
    _model_device,
    _resolve_model_base,
    _uses_t437_direct_decode,
)

from PIL import Image
import math


all_options = ['A', 'B', 'C', 'D']


def split_list(lst, n):
    """Split a sequence or DataFrame into n balanced chunks, allowing empty trailing chunks."""
    if n <= 0:
        raise ValueError(f"num_chunks must be positive, got {n}")
    total = len(lst)
    base, rem = divmod(total, n)
    chunks = []
    start = 0
    for idx in range(n):
        size = base + (1 if idx < rem else 0)
        chunks.append(lst[start:start + size])
        start += size
    return chunks


def get_chunk(lst, n, k):
    if not (0 <= k < n):
        raise IndexError(f"chunk_idx {k} out of range for num_chunks={n}")
    chunks = split_list(lst, n)
    return chunks[k]


def is_none(value):
    if value is None:
        return True
    if type(value) is float and math.isnan(value):
        return True
    if type(value) is str and value.lower() == 'nan':
        return True
    if type(value) is str and value.lower() == 'none':
        return True
    return False

def get_options(row, options):
    parsed_options = []
    for option in options:
        option_value = row[option]
        if is_none(option_value):
            break
        parsed_options.append(option_value)
    return parsed_options


def eval_model(args):
    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)
    effective_base = _resolve_model_base(model_path, args.model_base)
    direct_decode = _uses_t437_direct_decode()
    method_kwargs = {
        name: getattr(args, name) for name in ("num_task", "text_tower", "prefix_len", "cur_task", "num_tasks")
        if getattr(args, name) is not None
    }
    tokenizer, model, image_processor, context_len = _llava_builder.load_pretrained_model(
        model_path, effective_base, model_name, **method_kwargs
    )
    device = _model_device(model)
    image_dtype = torch.float16 if device.type == "cuda" else torch.float32

    questions = pd.read_table(os.path.expanduser(args.question_file))
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)
    ans_file = open(answers_file, "w")

    if 'plain' in model_name and 'finetune' not in model_name.lower() and 'mmtag' not in args.conv_mode:
        args.conv_mode = args.conv_mode + '_mmtag'
        print(f'It seems that this is a plain model, but it is not using a mmtag prompt, auto switching to {args.conv_mode}.')

    for index, row in tqdm(questions.iterrows(), total=len(questions)):
        options = get_options(row, all_options)
        cur_option_char = all_options[:len(options)]

        if args.all_rounds:
            num_rounds = len(options)
        else:
            num_rounds = 1

        for round_idx in range(num_rounds):
            idx = row['index']
            question = row['question']
            hint = row['hint']
            image = load_image_from_base64(row['image']).convert('RGB')
            if not is_none(hint):
                question = hint + '\n' + question
            for option_char, option in zip(all_options[:len(options)], options):
                question = question + '\n' + option_char + '. ' + option
            qs = cur_prompt = question
            if model.config.mm_use_im_start_end:
                qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
            else:
                qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

            if args.single_pred_prompt:
                if args.lang == 'cn':
                    qs = qs + '\n' + "请直接回答选项字母。"
                else:
                    qs = qs + '\n' + "Answer with the option's letter from the given choices directly."

            conv = conv_templates[args.conv_mode].copy()
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(device=device)

            image_tensor = process_images([image], image_processor, model.config)[0]
            # image_tensor = image_processor.preprocess(image, return_tensors='pt')['pixel_values'][0]

            stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
            extra_generate = {}
            if direct_decode:
                extra_generate["image_sizes"] = [image.size]
            if os.environ.get("MCITLIB_METHOD") == "pclr":
                extra_generate["instruction_ids"] = tokenizer(
                    cur_prompt.replace("<image>", "").strip(), return_tensors="pt"
                ).input_ids.to(input_ids.device)

            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor.unsqueeze(0).to(dtype=image_dtype, device=device),
                    do_sample=True if args.temperature > 0 else False,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    num_beams=args.num_beams,
                    # no_repeat_ngram_size=3,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                    **extra_generate,
                )

            outputs = decode_outputs(
                tokenizer, input_ids, output_ids,
                hooks=T437_OTHERS_HOOKS if direct_decode else None,
            )
            if outputs.endswith(stop_str):
                outputs = outputs[:-len(stop_str)]
            outputs = outputs.strip()

            ans_id = shortuuid.uuid()
            ans_file.write(json.dumps({"question_id": idx,
                                    "round_id": round_idx,
                                    "prompt": cur_prompt,
                                    "text": outputs,
                                    "options": options,
                                    "option_char": cur_option_char,
                                    "answer_id": ans_id,
                                    "model_id": model_name,
                                    "metadata": {}}) + "\n")
            ans_file.flush()

            # rotate options
            options = options[1:] + options[:1]
            cur_option_char = cur_option_char[1:] + cur_option_char[:1]
    ans_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=GENERAL_IMAGE_MAX_NEW_TOKENS)
    parser.add_argument("--all-rounds", action="store_true")
    parser.add_argument("--single-pred-prompt", action="store_true")
    parser.add_argument("--lang", type=str, default="en")
    parser.add_argument("--num-task", type=int)
    parser.add_argument("--text-tower", type=str)
    parser.add_argument("--prefix-len", type=int)
    parser.add_argument("--cur-task", type=int)
    parser.add_argument("--num-tasks", type=int)
    args = parser.parse_args()

    eval_model(args)

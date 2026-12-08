# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
import llava.model.builder as _llava_builder
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, KeywordsStoppingCriteria
from llava.mm_utils import get_model_name_from_path as _mm_get_model_name
from mcitlib.backbones.llava.eval_runners.coin.coin_utils import (
    UCIT_ANSWER_MAX_NEW_TOKENS, get_model_name_from_path as _coin_get_model_name,
)
from mcitlib.backbones.llava.eval_runners.coin._hooks import (
    RunnerHooks, decode_outputs, resolve_model_name,
)

from PIL import Image
import math


def split_list(lst, n):
    """Split a list into n balanced chunks, allowing empty trailing chunks when len(lst) < n."""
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


def eval_model(cli_args, hooks: RunnerHooks | None = None, *, loader=None):
    global args
    args = cli_args
    # Model
    disable_torch_init()
    model_path = os.path.expanduser(args.model_path)
    model_name = resolve_model_name(model_path, hooks=hooks, default_use_coin=True, coin_fn=_coin_get_model_name, mm_fn=_mm_get_model_name)
    active_loader = (globals().get("load_pretrained_model") or _llava_builder.load_pretrained_model) if loader is None else loader
    if hooks is not None and hooks.load_model is not None:
        tokenizer, model, image_processor, context_len = hooks.load_model(
            active_loader, model_path, args.model_base, model_name, args
        )
    else:
        tokenizer, model, image_processor, context_len = active_loader(model_path, args.model_base, model_name)
    if hooks is not None and hooks.post_load is not None:
        hooks.post_load(model, args)

    with open(os.path.expanduser(args.question_file), "r") as f:
        questions = json.load(f)
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")
    count = 0 
    for line in tqdm(questions):
        count += 1
        idx = line["question_id"]
        image_file = line["image"]
        qs = line["text"]

        cur_prompt = qs
        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()

        image = Image.open(os.path.join(args.image_folder, image_file)).convert('RGB')
        image_tensor = process_images([image], image_processor, model.config)[0]
        if hooks is not None and hooks.rgb_process_images:
            stop_str = None
        else:
            stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
            keywords = [stop_str]
            stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)

        gen_kwargs = dict(
            images=image_tensor.unsqueeze(0).half().cuda(),
            do_sample=True if args.temperature > 0 else False,
            temperature=args.temperature,
            top_p=args.top_p,
            num_beams=args.num_beams,
            max_new_tokens=UCIT_ANSWER_MAX_NEW_TOKENS,
            use_cache=True,
        )
        if hooks is not None and hooks.rgb_process_images:
            gen_kwargs['image_sizes'] = [image.size]
        if hooks is not None and hooks.pass_instruction_ids:
            gen_kwargs['instruction_ids'] = tokenizer(
                cur_prompt.replace("<image>", "").strip(), return_tensors="pt"
            ).input_ids.cuda()
        with torch.inference_mode():
            output_ids = model.generate(input_ids, **gen_kwargs)

        outputs = decode_outputs(tokenizer, input_ids, output_ids, hooks=hooks)
        if stop_str is not None and not (hooks is not None and hooks.direct_decode) and outputs.endswith(stop_str):
            outputs = outputs[:-len(stop_str)].strip()
        
        ans_id = shortuuid.uuid()
        ans_file.write(json.dumps({"question_id": idx,
                                   "prompt": cur_prompt,
                                   "text": outputs,
                                   "answer_id": ans_id,
                                   "model_id": model_name,
                                   "metadata": {}}) + "\n")
        ans_file.flush()
    ans_file.close()

def build_parser(hooks: RunnerHooks | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, default="")
    parser.add_argument("--question-file", type=str, default="tables/question.jsonl")
    parser.add_argument("--answers-file", type=str, default="answer.jsonl")
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=hooks.default_temperature if (hooks is not None and hooks.default_temperature is not None) else 0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    if hooks is not None and hooks.add_args is not None:
        hooks.add_args(parser)
    return parser


def run(hooks: RunnerHooks | None = None, *, loader=None) -> None:
    cli_args = build_parser(hooks).parse_args()
    eval_model(cli_args, hooks, loader=loader)


if __name__ == "__main__":
    run()


def __getattr__(name: str):
    if name == "load_pretrained_model":
        return _llava_builder.load_pretrained_model
    raise AttributeError(name)

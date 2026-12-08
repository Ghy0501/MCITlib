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
from mcitlib.backbones.llava.eval_runners.coin.coin_utils import get_model_name_from_path as _coin_get_model_name
from mcitlib.backbones.llava.eval_runners.coin._hooks import (
    RunnerHooks, decode_outputs, resolve_model_name,
)
from torch.utils.data import Dataset, DataLoader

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


def format_fin_question(text: str, answer: object = None, question_type: object = None) -> str:
    """Append the answer-format instruction matching the Fin question type."""
    ans = str(answer or "").strip().lower()
    qtype = str(question_type or "").strip().lower()
    if ans in {"yes", "no"}:
        return text + " Only answer with yes or no directly."
    if ans in {"true", "false"} or qtype == "true_false":
        return text + " Only answer with True or False directly."
    return text + " Answer with the given letter directly, e.g., A, B, C, D."


# Custom dataset class
class CustomDataset(Dataset):
    def __init__(self, questions, image_folder, tokenizer, image_processor, model_config, conv_mode=None):
        self.conv_mode = conv_mode
        self.questions = questions
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config

    def __getitem__(self, index):
        line = self.questions[index]
        image_file = line["image"]
        qs = format_fin_question(line["text"], line.get("answer"), line.get("question_type"))
        if self.model_config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        conv = conv_templates[self.conv_mode if self.conv_mode is not None else args.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        image = Image.open(os.path.join(self.image_folder, image_file)).convert('RGB')
        image_tensor = process_images([image], self.image_processor, self.model_config)[0]

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')

        return input_ids, image_tensor

    def __len__(self):
        return len(self.questions)


# DataLoader
def create_data_loader(questions, image_folder, tokenizer, image_processor, model_config, batch_size=1, num_workers=4, conv_mode=None):
    assert batch_size == 1, "batch_size must be 1"
    dataset = CustomDataset(questions, image_folder, tokenizer, image_processor, model_config, conv_mode=conv_mode)
    data_loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    return data_loader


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

    if 'plain' in model_name and 'finetune' not in model_name.lower() and 'mmtag' not in args.conv_mode:
        args.conv_mode = args.conv_mode + '_mmtag'
        print(f'It seems that this is a plain model, but it is not using a mmtag prompt, auto switching to {args.conv_mode}.')

    data_loader = create_data_loader(questions, args.image_folder, tokenizer, image_processor, model.config, conv_mode=args.conv_mode)

    for (input_ids, image_tensor), line in tqdm(zip(data_loader, questions), total=len(questions)):
        idx = line["question_id"]
        cur_prompt = line["text"]

        input_ids = input_ids.to(device='cuda', non_blocking=True)
        conv = conv_templates[args.conv_mode].copy()
        stop_str =conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str] # [</s>]
        stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)
        
        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=image_tensor.to(dtype=torch.float16, device='cuda', non_blocking=True),
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                stopping_criteria=[stopping_criteria],
                use_cache=True,
                **({"instruction_ids": tokenizer(cur_prompt.replace("<image>", "").strip(), return_tensors="pt").input_ids.cuda()} if (hooks is not None and hooks.pass_instruction_ids) else {}),
            )

        outputs = decode_outputs(tokenizer, input_ids, output_ids, hooks=hooks)

        ans_id = shortuuid.uuid()
        ans_file.write(json.dumps({"question_id": idx,
                                   "prompt": cur_prompt,
                                   "text": outputs,
                                   "answer_id": ans_id,
                                   "model_id": model_name,
                                   "metadata": {}}) + "\n")
        # ans_file.flush()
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
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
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

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
import argparse
import torch
import os
import json
from tqdm import tqdm
import shortuuid

from pathlib import Path
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
import llava.model.builder as _llava_builder
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path
from mcitlib.backbones.llava.eval_runners import GENERAL_IMAGE_MAX_NEW_TOKENS
from mcitlib.backbones.llava.eval_runners.coin._hooks import T437_OTHERS_HOOKS, decode_outputs
from torch.utils.data import Dataset, DataLoader

from PIL import Image


def _model_device(model) -> torch.device:
    device = getattr(model, "device", None)
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _uses_t437_direct_decode() -> bool:
    return os.environ.get("MCITLIB_MODEL_OVERRIDE") in {"sefe", "keeplora"}


def _resolve_model_base(model_path: str, model_base: str | None) -> str | None:
    if model_base is None:
        return None
    if os.environ.get("MCITLIB_METHOD") == "pclr":
        return model_base
    if _uses_t437_direct_decode():
        return None
    ckpt = Path(model_path)
    if (
        ckpt.is_dir()
        and (ckpt / "config.json").is_file()
        and not (ckpt / "adapter_config.json").is_file()
        and not (ckpt / "non_lora_trainables.bin").is_file()
        and not (ckpt / "pclr.pt").is_file()
    ):
        return None
    return model_base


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


# Custom dataset class
class CustomDataset(Dataset):
    def __init__(self, questions, image_folder, tokenizer, image_processor, model_config, conv_mode="llava_v1"):
        self.questions = questions
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config
        self.conv_mode = conv_mode

    def __getitem__(self, index):
        line = self.questions[index]
        image_file = line["image"]
        qs = line["text"]
        if self.model_config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        image = Image.open(os.path.join(self.image_folder, image_file)).convert('RGB')
        image_tensor = process_images([image], self.image_processor, self.model_config)[0]

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')

        return input_ids, image_tensor, image.size

    def __len__(self):
        return len(self.questions)


# DataLoader
def create_data_loader(
    questions, image_folder, tokenizer, image_processor, model_config,
    batch_size=1, num_workers=4, conv_mode="llava_v1",
):
    assert batch_size == 1, "batch_size must be 1"
    dataset = CustomDataset(questions, image_folder, tokenizer, image_processor, model_config, conv_mode=conv_mode)
    data_loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    return data_loader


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

    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)
    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)
    ans_file = open(answers_file, "w")

    if 'plain' in model_name and 'finetune' not in model_name.lower() and 'mmtag' not in args.conv_mode:
        args.conv_mode = args.conv_mode + '_mmtag'
        print(f'It seems that this is a plain model, but it is not using a mmtag prompt, auto switching to {args.conv_mode}.')

    if not questions:
        ans_file.close()
        return

    data_loader = create_data_loader(
        questions, args.image_folder, tokenizer, image_processor, model.config, conv_mode=args.conv_mode,
    )

    for (input_ids, image_tensor, image_size), line in tqdm(zip(data_loader, questions), total=len(questions)):
        idx = line["question_id"]
        cur_prompt = line["text"]

        input_ids = input_ids.to(device=device, non_blocking=(device.type == "cuda"))
        extra_generate = {}
        if direct_decode:
            extra_generate["image_sizes"] = [(int(image_size[0]), int(image_size[1]))]
        if os.environ.get("MCITLIB_METHOD") == "pclr":
            extra_generate["instruction_ids"] = tokenizer(
                cur_prompt.replace("<image>", "").strip(), return_tensors="pt"
            ).input_ids.to(input_ids.device)

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                images=image_tensor.to(dtype=image_dtype, device=device, non_blocking=(device.type == "cuda")),
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
                top_p=args.top_p,
                num_beams=args.num_beams,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                **extra_generate,
            )

        outputs = decode_outputs(
            tokenizer, input_ids, output_ids,
            hooks=T437_OTHERS_HOOKS if direct_decode else None,
        )

        ans_id = shortuuid.uuid()
        ans_file.write(json.dumps({"question_id": idx,
                                   "prompt": cur_prompt,
                                   "text": outputs,
                                   "answer_id": ans_id,
                                   "model_id": model_name,
                                   "metadata": {}}) + "\n")
        # ans_file.flush()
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
    parser.add_argument("--max_new_tokens", type=int, default=GENERAL_IMAGE_MAX_NEW_TOKENS)
    parser.add_argument("--num-task", type=int)
    parser.add_argument("--text-tower", type=str)
    parser.add_argument("--prefix-len", type=int)
    parser.add_argument("--cur-task", type=int)
    parser.add_argument("--num-tasks", type=int)
    args = parser.parse_args()

    eval_model(args)

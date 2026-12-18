# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 MCITlib authors
"""Recover image routing means from training inputs into a separate checkpoint tree."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ...paths import PathResolver, repo_root
from ...runner import build_sequence_commands
from .image_prototypes import FeatureSums, clip_inputs, read_history, validate_adapter, write_history

_FILES = ("adapter_config.json", "config.json", "adapter_model.bin")
_GUIDE_FLAGS = ("data_path", "image_folder", "model_name_or_path", "text_tower", "vision_tower",
                "version", "image_aspect_ratio", "model_max_length", "mm_use_im_start_end")


def digest(path):
    with path.open("rb") as handle:
        result = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
        return result.hexdigest()


def _flag(command, name):
    flag = "--" + name
    if command.argv.count(flag) != 1:
        raise ValueError(f"expected exactly one {flag} in training plan")
    return command.argv[command.argv.index(flag) + 1]


def recovery_plan(paths, source_root, backbone, benchmark, methods):
    """Require matching train inputs before sharing a CLIP pass across the two methods."""
    root = paths.paths.ckpt_root.resolve()
    source_root = source_root.expanduser().resolve()
    if source_root.is_relative_to(root) or root.is_relative_to(source_root):
        raise ValueError("use disjoint original and new checkpoint roots")
    tasks = {}
    for method in methods:
        commands = build_sequence_commands(repo_root() / "configs", backbone, method, benchmark, paths=paths)
        for cmd in commands:
            if cmd.kind != "train":
                continue
            inputs = {key: _flag(cmd, key) for key in _GUIDE_FLAGS}
            task = cmd.task_id
            expected, outputs = tasks.setdefault(task, (inputs, {}))
            if inputs != expected or task != int(_flag(cmd, "cur_task")) + 1:
                raise ValueError(f"incompatible guide inputs or task order at task {task}")
            if not Path(inputs["data_path"]).is_file():
                raise FileNotFoundError(inputs["data_path"])
            dest = Path(_flag(cmd, "output_dir"))
            src = source_root / dest.relative_to(root)
            if not dest.resolve().is_relative_to(root) or dest.exists() or dest.is_symlink():
                raise ValueError(f"expected a fresh destination under the new root: {dest}")
            for name in (*_FILES, "non_lora_trainables.bin"):
                if not (src / name).is_file() or not (src / name).stat().st_size:
                    raise FileNotFoundError(src / name)
            config = validate_adapter(src, method, task)
            if (config.get("r") != int(_flag(cmd, "lora_r")) or
                    config.get("lora_alpha") != int(_flag(cmd, "lora_alpha")) or
                    config.get("expert_num") != int(_flag(cmd, "expert_num"))):
                raise ValueError(f"adapter task or capacity mismatch: {src}")
            outputs[method] = (src, dest)
    if not tasks or any(set(items) != set(methods) for _, items in tasks.values()):
        raise ValueError("incomplete recovery plan")
    return tasks


class FrozenGuides:
    def __init__(self, inputs, backbone, device):
        from .overrides import import_llava

        import_llava()
        from transformers import (
            AutoTokenizer,
            CLIPImageProcessor,
            CLIPTextModel,
            CLIPVisionModelWithProjection,
        )

        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.settings = {key: inputs[key] for key in _GUIDE_FLAGS[2:]}
        tower = inputs["text_tower"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            inputs["model_name_or_path"], use_fast=True, padding_side="right",
            model_max_length=int(inputs["model_max_length"]),
        )
        self.tokenizer.pad_token = self.tokenizer.unk_token
        self.clip_tokenizer = AutoTokenizer.from_pretrained(tower, use_fast=True, padding_side="right")
        self.vision = CLIPVisionModelWithProjection.from_pretrained(tower).to(self.device, self.dtype).eval()
        self.text = CLIPTextModel.from_pretrained(tower).to(self.device, self.dtype).eval()
        if backbone == "internvl":
            from ..internvl.vision_tower import image_processor

            self.processor = image_processor(inputs["vision_tower"])
        else:
            if tower != inputs["vision_tower"]:
                raise ValueError("LLaVA recovery requires the training CLIP vision guide")
            self.processor = CLIPImageProcessor.from_pretrained(tower)

    @torch.inference_mode()
    def scan(self, inputs, batch_size):
        from .moe_train import (
            DataArguments,
            DataCollatorForSupervisedDataset,
            LazySupervisedDataset,
            conversation_lib,
        )

        if self.settings != {key: inputs[key] for key in self.settings}:
            raise ValueError("guide settings changed within this sequence")
        conversation_lib.default_conversation = conversation_lib.conv_templates[inputs["version"]]
        args = DataArguments(data_path=inputs["data_path"], image_folder=inputs["image_folder"],
                             is_multimodal=True, image_aspect_ratio=inputs["image_aspect_ratio"])
        args.image_processor = self.processor
        args.mm_use_im_start_end = inputs["mm_use_im_start_end"].lower() == "true"
        dataset = LazySupervisedDataset(args.data_path, self.tokenizer, args)
        batches = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                             collate_fn=DataCollatorForSupervisedDataset(self.tokenizer))
        sums = FeatureSums(self.device)
        for batch in batches:
            tokens = clip_inputs(self.tokenizer, self.clip_tokenizer, batch["input_ids"])
            text = self.text(**tokens.to(self.device)).pooler_output
            image = self.vision(batch["images"].to(self.device, self.dtype)).image_embeds
            sums.add(image, text)
        result = sums.finish()
        if result.count != len(dataset):
            raise ValueError("training sample count mismatch")
        return result


def export_checkpoint(src, dest, method, history, records):
    """Copy the original adapter unchanged and publish only a complete, reloaded boundary."""
    original = src / "non_lora_trainables.bin"
    state = torch.load(original, map_location="cpu", weights_only=True)
    write_history(state, method, history)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / dest.name
        staging.mkdir()
        for name in _FILES:
            shutil.copyfile(src / name, staging / name)
        adapter_hash = digest(src / "adapter_model.bin")
        if adapter_hash != digest(staging / "adapter_model.bin"):
            raise ValueError("adapter checksum mismatch")
        output = staging / original.name
        torch.save(state, output)
        restored = read_history(torch.load(output, map_location="cpu", weights_only=True), method, len(history))
        for old, new in zip(history, restored):
            if old.count != new.count or not torch.equal(old.image, new.image) or not torch.equal(old.text, new.text):
                raise ValueError("prototype reload mismatch")
        report = {"protocol": "mean-v1", "method": method, "source": "train-one-pass",
                  "adapter_sha256": adapter_hash, "source_non_lora_sha256": digest(original),
                  "non_lora_sha256": digest(output), "tasks": records}
        (staging / "image_prototypes.json").write_text(json.dumps(report, indent=2) + "\n")
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        staging.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, required=True, help="config with a new checkpoint root")
    parser.add_argument("--source-ckpt-root", type=Path, required=True)
    parser.add_argument("--backbone", choices=("llava", "internvl"), required=True)
    parser.add_argument("--benchmark", choices=("ucit", "mllm_dcl", "mllm_acl"), required=True)
    parser.add_argument("--method", choices=("disco", "hide", "both"), default="both")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    methods = ("disco", "hide") if args.method == "both" else (args.method,)
    plan = recovery_plan(PathResolver.from_file(args.paths), args.source_ckpt_root,
                         args.backbone, args.benchmark, methods)
    guides = None
    history, records = [], []
    for task in range(1, len(plan) + 1):
        inputs, outputs = plan[task]
        print(f"Task {task} train={inputs['data_path']} checkpoints={outputs}", flush=True)
        if args.dry_run:
            continue
        if guides is None:
            guides = FrozenGuides(inputs, args.backbone, args.device)
        data_hash = digest(Path(inputs["data_path"]))
        item = guides.scan(inputs, args.batch_size)
        history.append(item)
        records.append({"task": task, "samples": item.count, "train_sha256": data_hash,
                        "guide_dtype": str(guides.dtype)})
        for method, (src, dest) in outputs.items():
            export_checkpoint(src, dest, method, history, records)


if __name__ == "__main__":
    main()

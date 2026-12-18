# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 MCITlib authors
"""Image DISCO and HiDe guide statistics, independent of model precision and optimizer state."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

_FIELDS = {
    "disco": ("global_image_feature", "global_text_feature"),
    "hide": ("image_anchors", "text_anchors"),
}
_COUNTERS = ("image_boundary", "text_boundary")


def clip_inputs(tokenizer, clip_tokenizer, input_ids):
    """Use the same first instruction in training, reconstruction and generation."""
    ids = input_ids.detach().cpu()
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.unk_token_id
    ids = ids.masked_fill(ids == -200, pad)
    decoded = tokenizer.batch_decode(ids, skip_special_tokens=True)
    instructions = ["\n".join(text.split("\n")[1:]).split(" ASSISTANT")[0] for text in decoded]
    return clip_tokenizer(instructions, padding="longest", max_length=77, truncation=True, return_tensors="pt")


@dataclass(frozen=True)
class Prototype:
    image: torch.Tensor
    text: torch.Tensor
    count: int

    def validate(self):
        if self.count <= 0:
            raise ValueError("image prototype has no observations")
        for value in (self.image, self.text):
            if value.dtype != torch.float32 or value.shape != (768,) or not torch.isfinite(value).all():
                raise ValueError("invalid FP32 image routing prototype")


class FeatureSums:
    """Rank-local tensors stay outside nn.Module so dtype casts and DDP broadcasts cannot alter them."""

    def __init__(self, device):
        self.total = torch.zeros(2, 768, dtype=torch.float32, device=device)
        self.count = torch.zeros((), dtype=torch.int64, device=device)

    @torch.no_grad()
    def add(self, image, text):
        if image.ndim != 2 or image.shape != text.shape or image.size(1) != 768:
            raise ValueError("expected paired [batch, 768] CLIP features")
        self.total[0].add_(image.sum(0, dtype=torch.float32))
        self.total[1].add_(text.sum(0, dtype=torch.float32))
        self.count.add_(image.size(0))

    def finish(self, *, distributed=False):
        total, count = self.total.clone(), self.count.clone()
        if distributed and dist.is_available() and dist.is_initialized():
            # Only the current task is reduced. Prior means are already global.
            dist.all_reduce(total)
            dist.all_reduce(count)
        n = int(count.item())
        if n <= 0:
            raise ValueError("cannot finalize empty image routing statistics")
        image, text = (total / n).cpu()
        result = Prototype(image, text, n)
        result.validate()
        return result


def _key(state, field, task):
    suffix = f"{field}.{task}"
    matches = [key for key in state if key == suffix or key.endswith("." + suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one routing tensor {suffix}")
    return matches[0]


def validate_adapter(path, method, seen):
    config = json.loads((Path(path) / "adapter_config.json").read_text())
    kind = {"disco": "MOE_LORA_CoIN", "hide": "MOE_LORA_HiDe"}[method]
    if (seen < 1 or config.get("peft_type") != kind or config.get("cur_task") != seen - 1
            or int(config.get("expert_num", 0)) < seen):
        raise ValueError(f"{method} adapter does not match seen task count {seen}: {path}")
    return config


def read_history(state, method, seen):
    history = []
    for i in range(seen):
        counts = [state[_key(state, field, i)] for field in _COUNTERS]
        if any(c.dtype != torch.int64 or c.numel() != 1 for c in counts) or not torch.equal(*counts):
            raise ValueError("invalid or legacy counters, rebuild with mcitlib.backbones.llava.rebuild_prototypes")
        image, text = (state[_key(state, field, i)].flatten() for field in _FIELDS[method])
        item = Prototype(image, text, int(counts[0].item()))
        item.validate()
        history.append(item)
    return history


def write_history(state, method, history):
    """Replace only routing entries of a non-LoRA state, retaining original names and slot shapes."""
    if not history:
        raise ValueError("cannot write empty image routing history")
    for i, item in enumerate(history):
        item.validate()
        for field, value in zip(_FIELDS[method], (item.image, item.text)):
            key = _key(state, field, i)
            state[key] = value.reshape_as(state[key]).clone()
        for field in _COUNTERS:
            key = _key(state, field, i)
            state[key] = torch.full_like(state[key], item.count, dtype=torch.int64)


@torch.no_grad()
def observe(model, method, image, text):
    if not hasattr(model, "_image_sums"):
        model._image_sums = FeatureSums(image.device)
    sums = model._image_sums
    sums.add(image, text)
    # Keep the private models' legacy feature views available to callers. They
    # never feed back into accumulation or the persisted boundary.
    for field, value in zip(_FIELDS[method], sums.total / sums.count):
        slot = getattr(model, field)[model.cur_task]
        slot.copy_(value.view_as(slot))


def finish_training(model, method, state):
    history = getattr(model, "_image_history", [])
    if len(history) != model.cur_task or not hasattr(model, "_image_sums"):
        raise ValueError("missing prior image history or current task observations")
    item = model._image_sums.finish(distributed=True)
    write_history(state, method, [*history, item])


def install_history(model, method, state, seen):
    history = read_history(state, method, seen)
    device = getattr(model, _FIELDS[method][0])[0].device
    model._image_bank = torch.stack([torch.stack((p.image, p.text)) for p in history]).to(device)


@torch.no_grad()
def routing_weights(model, method, image, text):
    seen = model.expert_num
    if not 1 <= seen <= len(getattr(model, _FIELDS[method][0])):
        raise ValueError("invalid seen expert count")
    bank = getattr(model, "_image_bank", None)
    if bank is None:
        # Standalone private models and explicitly selected legacy evaluation.
        fields = [getattr(model, name) for name in _FIELDS[method]]
        bank = torch.stack([torch.stack([field[i].flatten().float() for field in fields]) for i in range(seen)])
    if bank.size(0) != seen:
        raise ValueError("routing history and seen expert count disagree")
    bank = bank.to(text.device)
    if method == "disco":
        scores = F.cosine_similarity(bank[:, 1], text.float().mean(0), dim=-1)
        return F.softmax(scores / 0.05, dim=0).tolist()
    # HiDe keeps the original maximum per modality and the final-layer gate.
    image_sim = F.cosine_similarity(image.float()[:, None], bank[:, 0], dim=-1).amax(0)
    text_sim = F.cosine_similarity(text.float()[:, None], bank[:, 1], dim=-1).amax(0)
    return F.softmax((image_sim + text_sim) / 2 / 0.1, dim=0).tolist()

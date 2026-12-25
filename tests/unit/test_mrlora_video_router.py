# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Regression tests for CL-VISTA MR-LoRA router training batch scaling, max_new_tokens, and join fallback."""
from __future__ import annotations

from pathlib import Path

import pytest

from mcitlib.backbones.video.binding import template
from mcitlib.backbones.video.protocol import routed_predictions
from mcitlib.backbones.video.workflow import TASKS, build_cl_vista_plan
from mcitlib.registry import VIDEO_BACKBONES


@pytest.mark.parametrize("backbone", sorted(VIDEO_BACKBONES))
@pytest.mark.parametrize("gpu_count", (1, 2, 4, 8))
def test_video_mrlora_router_small_batch_and_max_tokens(repo_root: Path, tmp_path: Path, backbone: str, gpu_count: int) -> None:
    node = template(tmp_path)
    plan = build_cl_vista_plan(
        repo_root / "configs",
        node,
        backbone,
        "mrlora",
        "full",
        f"router-cfg-{gpu_count}",
        gpu_count=gpu_count,
        judge_directory=tmp_path,
        per_device_batch_size=4 if gpu_count <= 4 else 2,
        skip_score=True,
    )
    router_trains = [cmd for cmd in plan if cmd.kind == "train" and cmd.sequence == "router"]
    expert_trains = [cmd for cmd in plan if cmd.kind == "train" and cmd.sequence != "router"]
    router_gens = [cmd for cmd in plan if cmd.kind == "generate" and cmd.metadata.get("router")]
    expert_gens = [cmd for cmd in plan if cmd.kind == "generate" and not cmd.metadata.get("router")]
    route_joins = [cmd for cmd in plan if cmd.kind == "route"]

    assert len(router_trains) == 8
    assert len(expert_trains) == 8
    assert len(router_gens) == 64
    assert len(expert_gens) == 64
    assert len(route_joins) == 64

    for cmd in router_trains:
        bs = int(cmd.argv[cmd.argv.index("--per_device_train_batch_size") + 1])
        ga = int(cmd.argv[cmd.argv.index("--gradient_accumulation_steps") + 1])
        epochs = int(float(cmd.argv[cmd.argv.index("--num_train_epochs") + 1]))
        assert gpu_count * bs * ga == 16
        assert epochs == 30

    for cmd in expert_trains:
        bs = int(cmd.argv[cmd.argv.index("--per_device_train_batch_size") + 1])
        ga = int(cmd.argv[cmd.argv.index("--gradient_accumulation_steps") + 1])
        assert gpu_count * bs * ga == 64

    for cmd in router_gens:
        assert "--router" in cmd.argv
        assert cmd.argv[cmd.argv.index("--max-new-tokens") + 1] == "16"

    for cmd in expert_gens:
        assert "--router" not in cmd.argv
        assert "--max-new-tokens" not in cmd.argv

    for cmd in route_joins:
        assert "--fallback-expert" in cmd.argv
        fb = cmd.argv[cmd.argv.index("--fallback-expert") + 1]
        assert fb == TASKS[cmd.task_id - 1]


def test_video_mrlora_large_per_device_bs_clamps_router_safely(repo_root: Path, tmp_path: Path) -> None:
    node = template(tmp_path)
    plan = build_cl_vista_plan(
        repo_root / "configs",
        node,
        "videollama2",
        "mrlora",
        "full",
        "clamp-check",
        gpu_count=4,
        judge_directory=tmp_path,
        per_device_batch_size=8,
        skip_score=True,
    )
    router_train = next(cmd for cmd in plan if cmd.kind == "train" and cmd.sequence == "router")
    expert_train = next(cmd for cmd in plan if cmd.kind == "train" and cmd.sequence != "router")
    assert int(router_train.argv[router_train.argv.index("--per_device_train_batch_size") + 1]) == 4
    assert int(router_train.argv[router_train.argv.index("--gradient_accumulation_steps") + 1]) == 1
    assert int(expert_train.argv[expert_train.argv.index("--per_device_train_batch_size") + 1]) == 8
    assert int(expert_train.argv[expert_train.argv.index("--gradient_accumulation_steps") + 1]) == 2


def test_routed_predictions_parses_single_label_and_audits_fallback() -> None:
    questions = [
        {"question_id": "q1", "question": "How many cars?"},
        {"question_id": "q2", "question": "Where is the chair?"},
        {"question_id": "q3", "question": "Which expert?"},
        {"question_id": "q4", "question": "Ambiguous output?"},
    ]
    router_rows = [
        {"question_id": "q1", "pred": "F."},
        {"question_id": "q2", "pred": "(G) spatial"},
        {"question_id": "q3", "pred": ""},
        {"question_id": "q4", "pred": "A or B"},
    ]
    expert_rows = {
        "counting": [
            {"question_id": q["question_id"], "question": q["question"], "pred": f"cnt:{q['question_id']}"}
            for q in questions
        ],
        "space": [
            {"question_id": q["question_id"], "question": q["question"], "pred": f"spc:{q['question_id']}"}
            for q in questions
        ],
    }

    # Strict mode (default fallback_expert=None) reports invalid router outputs as missing
    strict_rows, strict_audit = routed_predictions(questions, router_rows, expert_rows)
    assert [r["expert"] for r in strict_rows] == ["counting", "space"]
    assert len(strict_audit["missing"]) == 2

    # Fallback mode resolves noisy outputs deterministically and records them transparently
    rows, audit = routed_predictions(questions, router_rows, expert_rows, fallback_expert="counting")
    assert len(rows) == 4
    assert [r["expert"] for r in rows] == ["counting", "space", "counting", "counting"]
    assert rows[2]["router_fallback"] is True
    assert rows[3]["router_fallback"] is True
    assert audit["missing"] == []
    assert audit["fallback_count"] == 2
    assert audit["label_counts"] == {"F": 1, "G": 1}

    # Structural errors (missing router question ID) still fail strictly even with fallback_expert
    partial_rows, partial_audit = routed_predictions(questions, router_rows[:-1], expert_rows, fallback_expert="counting")
    assert len(partial_rows) == 3
    assert len(partial_audit["missing"]) == 1
    assert partial_audit["missing"][0]["reason"] == "router_prediction_missing"


def test_videollava_router_output_uses_deterministic_greedy_decoding(monkeypatch) -> None:
    import sys
    from contextlib import nullcontext
    from types import ModuleType, SimpleNamespace

    from mcitlib.backbones.video import general_routed, worker

    class FakeTensor:
        def __init__(self, data):
            self.data = data
            self.shape = (len(data), len(data[0])) if data and isinstance(data[0], list) else (len(data),)

        def half(self):
            return self

        def unsqueeze(self, dim):
            assert dim == 0
            return FakeTensor([self.data])

        def to(self, device):
            self.device = device
            return self

        def __getitem__(self, item):
            if isinstance(item, tuple):
                _, col_slice = item
                return [row[col_slice] for row in self.data]
            return self.data[item]

    class FakeConv:
        roles = ("USER", "ASSISTANT")
        sep = " "
        sep2 = "</s>"
        sep_style = "TWO"

        def __init__(self):
            self.messages = []

        def copy(self):
            return FakeConv()

        def append_message(self, role, msg):
            self.messages.append((role, msg))

        def get_prompt(self):
            return f"PROMPT:{self.messages[0][1]}"

    vl_pkg = ModuleType("videollava")
    vl_const = ModuleType("videollava.constants")
    vl_const.DEFAULT_IMAGE_TOKEN = "<image>"
    vl_const.DEFAULT_VID_START_TOKEN = "<vid_start>"
    vl_const.DEFAULT_VID_END_TOKEN = "<vid_end>"
    vl_const.IMAGE_TOKEN_INDEX = -200
    vl_conv = ModuleType("videollava.conversation")
    vl_conv.SeparatorStyle = SimpleNamespace(TWO="TWO")
    vl_conv.conv_templates = {"llava_v1": FakeConv()}
    vl_eval = ModuleType("videollava.eval")
    vl_router = ModuleType("videollava.eval.run_inference_video_qa_router")
    vl_router.ROUTER_PROMPT_PREFIX = "PREFIX:"
    vl_router.ROUTER_PROMPT_SUFFIX = ":SUFFIX"
    vl_mm = ModuleType("videollava.mm_utils")
    vl_mm.tokenizer_image_token = lambda prompt, tok, idx, return_tensors: FakeTensor([10, 11, 12])
    vl_mm.KeywordsStoppingCriteria = lambda keywords, tok, ids: ("stop", keywords)

    for name, mod in [
        ("videollava", vl_pkg),
        ("videollava.constants", vl_const),
        ("videollava.conversation", vl_conv),
        ("videollava.eval", vl_eval),
        ("videollava.eval.run_inference_video_qa_router", vl_router),
        ("videollava.mm_utils", vl_mm),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))

    calls = []

    class FakeModel:
        config = SimpleNamespace(mm_use_im_start_end=False, max_position_embeddings=4096,
                                 tokenizer_model_max_length=3072)

        def prepare_inputs_labels_for_multimodal(self):
            assert self.config.tokenizer_model_max_length is None
            return None, None, None, None, SimpleNamespace(shape=(1, 3352, 1)), None

        def generate(self, input_ids, **kwargs):
            self.prepare_inputs_labels_for_multimodal()
            calls.append(kwargs)
            return FakeTensor([[10, 11, 12, 99]])

    class FakeProcessor:
        def preprocess(self, video, return_tensors):
            return {"pixel_values": [FakeTensor([1.0])]}

    class FakeTokenizer:
        def batch_decode(self, token_lists, skip_special_tokens):
            assert token_lists == [[99]] and skip_special_tokens
            return [" F</s> "]

    out = worker.videollava_router_output(
        FakeModel(), FakeProcessor(), FakeTokenizer(), "clip.mp4", "How many?", device="cuda:0", max_new_tokens=24
    )
    assert out == "F"
    assert len(calls) == 1
    assert calls[0]["do_sample"] is False
    assert "temperature" not in calls[0]
    assert calls[0]["max_new_tokens"] == 24
    assert calls[0]["use_cache"] is True

    # General video routed inference also routes Video-LLaVA through the deterministic helper.
    calls.clear()
    out_gen = general_routed._infer_router_one(
        "videollava", FakeModel(), {"video": FakeProcessor()}, FakeTokenizer(), "clip.mp4", "How many?", 20
    )
    assert out_gen == "F"
    assert calls[0]["do_sample"] is False
    assert "temperature" not in calls[0]
    assert calls[0]["max_new_tokens"] == 20


def test_videollava_router_bfloat16_promotion_and_video_tensor_dtype(monkeypatch) -> None:
    import sys
    from contextlib import nullcontext
    from types import ModuleType, SimpleNamespace

    from mcitlib.backbones.video import worker

    fake_bf16 = "fake_bfloat16"
    fake_fp16 = "fake_float16"
    fake_torch = SimpleNamespace(
        bfloat16=fake_bf16,
        float16=fake_fp16,
        inference_mode=nullcontext,
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeTower:
        def __init__(self):
            self.dtype = fake_fp16
            self.to_calls = []

        def to(self, *, dtype=None):
            self.to_calls.append(dtype)
            self.dtype = dtype
            return self

    class FakeModel:
        config = SimpleNamespace(mm_use_im_start_end=False, max_position_embeddings=4096,
                                 tokenizer_model_max_length=3072)

        def __init__(self):
            self.dtype = fake_fp16
            self.to_calls = []
            self.video_tower = FakeTower()
            self.image_tower = FakeTower()

        def to(self, *, dtype=None):
            self.to_calls.append(dtype)
            self.dtype = dtype
            return self

        def get_video_tower(self):
            return self.video_tower

        def get_image_tower(self):
            return self.image_tower

        def prepare_inputs_labels_for_multimodal(self):
            return None, None, None, None, SimpleNamespace(shape=(1, 2500, 1)), None

        def generate(self, input_ids, **kwargs):
            self.last_images = kwargs["images"]
            return FakeTensor([[10, 11, 12, 99]])

    class FakeTensor:
        def __init__(self, data):
            self.data = data
            self.shape = (len(data), len(data[0])) if data and isinstance(data[0], list) else (len(data),)
            self.device = None
            self.dtype = None

        def unsqueeze(self, dim):
            assert dim == 0
            return FakeTensor([self.data])

        def to(self, device=None, dtype=None):
            self.device = device
            self.dtype = dtype
            return self

        def __getitem__(self, item):
            if isinstance(item, tuple):
                _, col_slice = item
                return [row[col_slice] for row in self.data]
            return self.data[item]

    model = FakeModel()
    promoted = worker.ensure_videollava_router_dtype(model)
    assert promoted is model
    assert model.dtype == fake_bf16
    assert model.to_calls == [fake_bf16]
    assert model.video_tower.dtype == fake_bf16
    assert model.image_tower.dtype == fake_bf16

    class FakeConv:
        roles = ("USER", "ASSISTANT")
        sep = " "
        sep2 = "</s>"
        sep_style = "TWO"

        def __init__(self):
            self.messages = []

        def copy(self):
            return FakeConv()

        def append_message(self, role, msg):
            self.messages.append((role, msg))

        def get_prompt(self):
            return f"PROMPT:{self.messages[0][1]}"

    vl_pkg = ModuleType("videollava")
    vl_const = ModuleType("videollava.constants")
    vl_const.DEFAULT_IMAGE_TOKEN = "<image>"
    vl_const.DEFAULT_VID_START_TOKEN = "<vid_start>"
    vl_const.DEFAULT_VID_END_TOKEN = "<vid_end>"
    vl_const.IMAGE_TOKEN_INDEX = -200
    vl_conv = ModuleType("videollava.conversation")
    vl_conv.SeparatorStyle = SimpleNamespace(TWO="TWO")
    vl_conv.conv_templates = {"llava_v1": FakeConv()}
    vl_eval = ModuleType("videollava.eval")
    vl_router = ModuleType("videollava.eval.run_inference_video_qa_router")
    vl_router.ROUTER_PROMPT_PREFIX = "PREFIX:"
    vl_router.ROUTER_PROMPT_SUFFIX = ":SUFFIX"
    vl_mm = ModuleType("videollava.mm_utils")
    vl_mm.tokenizer_image_token = lambda prompt, tok, idx, return_tensors: FakeTensor([10, 11, 12])
    vl_mm.KeywordsStoppingCriteria = lambda keywords, tok, ids: ("stop", keywords)

    for name, mod in [
        ("videollava", vl_pkg),
        ("videollava.constants", vl_const),
        ("videollava.conversation", vl_conv),
        ("videollava.eval", vl_eval),
        ("videollava.eval.run_inference_video_qa_router", vl_router),
        ("videollava.mm_utils", vl_mm),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    class FakeProcessor:
        def preprocess(self, video, return_tensors):
            return {"pixel_values": [FakeTensor([1.0])]}

    class FakeTokenizer:
        def batch_decode(self, token_lists, skip_special_tokens):
            return ["D"]

    out = worker.videollava_router_output(
        model, FakeProcessor(), FakeTokenizer(), "clip.mp4", "Traffic?", device="cuda:0", max_new_tokens=16
    )
    assert out == "D"
    assert model.last_images[0].device == "cuda:0"
    assert model.last_images[0].dtype == fake_bf16

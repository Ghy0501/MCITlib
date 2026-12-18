# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 MCITlib authors
"""Image route history, mixed precision and adapter reuse."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from mcitlib.backbones.llava import image_prototypes as ip  # noqa: E402
from mcitlib.backbones.llava.rebuild_prototypes import export_checkpoint  # noqa: E402


def slots(method, tasks=3):
    shape = (768,) if method == "disco" else (1, 768)
    return {f"base_model.model.{name}.{i}": torch.ones(
        shape if "boundary" not in name else (1,), dtype=torch.bfloat16,
    ) for i in range(tasks) for name in (*ip._FIELDS[method], *ip._COUNTERS)}


def test_counter_and_feature_sums_survive_bf16_plateau_and_unequal_ranks(monkeypatch):
    sums = ip.FeatureSums("cpu")
    image = torch.ones(4, 768, dtype=torch.bfloat16)
    for _ in range(1025):
        sums.add(image, image * 2)
    assert sums.count.dtype == torch.int64
    assert sums.finish().count == 4100
    monkeypatch.setattr(ip.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(ip.dist, "is_available", lambda: True)
    monkeypatch.setattr(ip.dist, "all_reduce", lambda t: t.add_(3 if t.ndim == 0 else 12))
    result = sums.finish(distributed=True)
    assert result.count == 4103
    assert result.text.dtype == result.image.dtype == torch.float32
    torch.testing.assert_close(result.image, torch.full((768,), 4112 / 4103))
    torch.testing.assert_close(result.text, torch.full((768,), 8212 / 4103))
    assert sums.finish().count == 4100


@pytest.mark.parametrize("method", ["disco", "hide"])
def test_train_then_reload_preserves_previous_task_and_seen_gate(method):
    fields = ip._FIELDS[method]
    model = SimpleNamespace(cur_task=1, expert_num=2)
    for name in fields:
        setattr(model, name, torch.randn(3, 768, dtype=torch.bfloat16))
    state = slots(method)
    with pytest.raises(ValueError, match="legacy"):
        ip.read_history(state, method, 1)
    a, b = torch.eye(2, 768)
    first = ip.Prototype(a, b, 50001)
    ip.write_history(state, method, [first])
    model._image_history = ip.read_history(state, method, 1)
    ip.observe(model, method, b[None], a[None])
    ip.finish_training(model, method, state)
    restored = ip.read_history(state, method, 2)
    assert [p.count for p in restored] == [50001, 1]
    assert torch.equal(restored[0].image, a) and torch.equal(restored[1].image, b)
    ip.install_history(model, method, state, 2)
    scores = ip.routing_weights(model, method, a[None], a[None])
    if method == "disco":
        assert scores == pytest.approx([0, 1], abs=1e-6)
    else:
        assert scores == pytest.approx([0.5, 0.5])
    assert len(scores) == 2
    with pytest.raises(ValueError, match="legacy"):
        ip.read_history(state, method, 3)
    state["base_model.model.text_boundary.1"].add_(1)
    with pytest.raises(ValueError, match="counters"):
        ip.read_history(state, method, 2)


@pytest.mark.parametrize("method", ["disco", "hide"])
def test_rebuild_export_preserves_original_and_projector(tmp_path, method):
    old, new = tmp_path / "original", tmp_path / "new"
    old.mkdir()
    for name in ("adapter_model.bin", "adapter_config.json", "config.json"):
        (old / name).write_bytes(b"untouched")
    state = slots(method)
    projector = torch.randn(8, 2)
    state["model.mm_projector.weight"] = projector
    name = "non_lora_trainables.bin"
    torch.save(state, old / name)
    original = (old / name).read_bytes()
    history = [ip.Prototype(torch.randn(768), torch.randn(768), 24037)]
    export_checkpoint(old, new, method, history, [{"task": 1}])
    assert original == (old / name).read_bytes()
    assert (new / "adapter_model.bin").read_bytes() == b"untouched"
    updated = torch.load(new / name, weights_only=True)
    assert torch.equal(updated["model.mm_projector.weight"], projector)
    assert ip.read_history(updated, method, 1)[0].count == 24037
    assert json.loads((new / "image_prototypes.json").read_text())["protocol"] == "mean-v1"
    with pytest.raises(FileExistsError):
        export_checkpoint(old, new, method, history, [])


def test_input_sanitization_uses_only_instruction():
    class Tokenizer:
        pad_token_id = 0

        def batch_decode(self, ids, **kwargs):
            assert ids.tolist() == [[1, 0, 2]]
            return ["USER:\nWhich color? ASSISTANT: red"]

    encoded = ip.clip_inputs(Tokenizer(), lambda text, **kw: text, torch.tensor([[1, -200, 2]]))
    assert encoded == ["Which color?"]


def test_empty_or_nonfinite_prototype_rejected():
    sums = ip.FeatureSums("cpu")
    with pytest.raises(ValueError, match="empty"):
        sums.finish()
    sums.add(torch.ones(1, 768), torch.full((1, 768), float("nan")))
    with pytest.raises(ValueError, match="invalid FP32"):
        sums.finish()


@pytest.mark.parametrize("benchmark,n", [("ucit", 6), ("mllm_dcl", 5), ("mllm_acl", 4)])
@pytest.mark.parametrize("backbone", ["llava", "internvl"])
def test_recovery_cli_uses_one_scan_per_task_and_prefix_only(
    tmp_path, repo_root, monkeypatch, benchmark, n, backbone,
):
    import sys
    from pathlib import Path

    from mcitlib.backbones.llava import rebuild_prototypes as repair
    from mcitlib.paths import PathResolver
    from mcitlib.runner import build_sequence_commands

    old = tmp_path / "old"
    new = tmp_path / "new"
    profile = tmp_path / "profile.yaml"
    profile.write_text(f"data_root: {tmp_path}/data\nckpt_root: {new}\n")
    paths = PathResolver.from_file(profile, repo_root)
    expected = {}
    for method in ("disco", "hide"):
        commands = build_sequence_commands(repo_root / "configs", backbone, method, benchmark, paths=paths)
        for cmd in commands:
            if cmd.kind != "train":
                continue
            inputs = Path(repair._flag(cmd, "data_path"))
            inputs.parent.mkdir(parents=True, exist_ok=True)
            inputs.write_text(json.dumps([{"task": cmd.task_id}]))
            output = Path(repair._flag(cmd, "output_dir"))
            source = old / output.relative_to(new)
            source.mkdir(parents=True)
            config = {"cur_task": cmd.task_id - 1, "expert_num": n, "r": n * 32, "lora_alpha": n * 64,
                      "peft_type": "MOE_LORA_CoIN" if method == "disco" else "MOE_LORA_HiDe"}
            (source / "adapter_config.json").write_text(json.dumps(config))
            (source / "config.json").write_text("{}")
            (source / "adapter_model.bin").write_bytes(b"weight")
            torch.save(slots(method, n), source / "non_lora_trainables.bin")
            expected[method, cmd.task_id] = output

    calls = []

    class Guides:
        dtype = torch.float32

        def __init__(self, *args):
            pass

        def scan(self, inputs, batch_size):
            task = json.loads(Path(inputs["data_path"]).read_text())[0]["task"]
            calls.append(task)
            return ip.Prototype(torch.ones(768) * task, torch.ones(768) / task, 12000 + task)

    monkeypatch.setattr(repair, "FrozenGuides", Guides)
    argv = ["recover", "--paths", str(profile), "--source-ckpt-root", str(old),
            "--backbone", backbone, "--benchmark", benchmark]
    monkeypatch.setattr(sys, "argv", [*argv, "--dry-run"])
    repair.main()
    assert not new.exists() and not calls
    monkeypatch.setattr(sys, "argv", argv)
    repair.main()
    assert calls == list(range(1, n + 1))
    for (method, task), path in expected.items():
        saved = torch.load(path / "non_lora_trainables.bin", weights_only=True)
        assert [p.count for p in ip.read_history(saved, method, task)] == list(range(12001, 12001 + task))
        if task < n:
            with pytest.raises(ValueError, match="legacy"):
                ip.read_history(saved, method, task + 1)
    with pytest.raises(ValueError, match="fresh destination"):
        repair.main()

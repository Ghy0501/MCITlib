# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Unit tests for multi-GPU and GPU-accumulated KeepLoRA video subspace extraction."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, Dataset

from mcitlib.backbones.video import keep_subspace as ks


class _ToyVideoDataset(Dataset):
    def __init__(self, n: int, dim: int = 8):
        gen = torch.Generator().manual_seed(1234)
        self.xs = torch.randn(n, dim, generator=gen)
        self.ys = torch.randn(n, dim, generator=gen)

    def __len__(self) -> int:
        return len(self.xs)

    def __getitem__(self, idx: int):
        return {"x": self.xs[idx], "y": self.ys[idx]}


def _collate(items):
    return {
        "x": torch.stack([it["x"] for it in items]),
        "y": torch.stack([it["y"] for it in items]),
    }


def _move_batch(batch, device):
    return {k: v.to(device=device) for k, v in batch.items()}


class _ToyModel(torch.nn.Module):
    def __init__(self, dim: int = 8, *, drop_second_grad: bool = False):
        super().__init__()
        torch.manual_seed(7)
        self.frozen = torch.nn.Linear(dim, dim, bias=False)
        self.l1 = torch.nn.Linear(dim, dim, bias=False)
        self.l2 = torch.nn.Linear(dim, dim, bias=False)
        self.drop_second_grad = drop_second_grad

    def forward(self, x, y):
        h = torch.relu(self.l1(self.frozen(x)))
        out = h if self.drop_second_grad else self.l2(h)
        loss = torch.nn.functional.mse_loss(out, y)
        return SimpleNamespace(loss=loss)


def _reference_running_mean(model, dataset, targets, indices):
    """Exact original running-mean reference implementation."""
    means = {}
    model.requires_grad_(False).train()
    for p in targets.values():
        p.requires_grad_(True)
    for count, idx in enumerate(indices, 1):
        sample = _collate([dataset[idx]])
        loss = model(**sample).loss
        loss.backward()
        for name, p in targets.items():
            cur = p.grad.detach().to(device="cpu", dtype=torch.float32)
            if count == 1:
                means[name] = cur
            else:
                means[name].mul_((count - 1) / count).add_(cur, alpha=1 / count)
        model.zero_grad(set_to_none=True)
    return means


def test_video_gradients_modes_match_reference_running_mean():
    dataset = _ToyVideoDataset(11, dim=8)
    loader = DataLoader(dataset, batch_size=1, collate_fn=_collate)
    model = _ToyModel(dim=8)
    targets = {"l1.weight": model.l1.weight, "l2.weight": model.l2.weight}
    indices = torch.linspace(0, len(dataset) - 1, max(1, int(len(dataset) * 0.7))).long().tolist()

    ref = _reference_running_mean(model, dataset, targets, indices)

    for mode in ("cpu", "gpu", "gpu_hook"):
        got, got_indices = ks.video_gradients(
            model,
            loader,
            targets,
            torch.device("cpu"),
            0.7,
            accum_mode=mode,
            num_workers=0,
            log_every=0,
            move_batch_fn=_move_batch,
        )
        assert got_indices == indices
        assert list(got.keys()) == list(targets.keys())
        for name in targets:
            assert got[name].dtype == torch.float32
            assert torch.allclose(got[name], ref[name], atol=1e-6, rtol=1e-5), f"mismatch in mode={mode}"
        # Verify post-accumulate hooks were removed cleanly (subsequent backward keeps .grad).
        sample = _collate([dataset[0]])
        model(**sample).loss.backward()
        assert model.l1.weight.grad is not None
        assert model.l2.weight.grad is not None
        model.zero_grad(set_to_none=True)


@pytest.mark.parametrize("world_size,n_samples,ratio", [
    (2, 10, 0.7),   # 7 samples across 2 ranks (4 + 3)
    (4, 10, 0.7),   # 7 samples across 4 ranks (2 + 2 + 2 + 1)
    (4, 10, 0.2),   # 2 samples across 4 ranks (1 + 1 + 0 + 0, empty shards!)
    (3, 15, 0.5),   # 7 samples across 3 ranks (3 + 2 + 2)
])
def test_sharded_sums_match_single_worker_exact_mean(world_size, n_samples, ratio):
    dataset = _ToyVideoDataset(n_samples, dim=8)
    loader = DataLoader(dataset, batch_size=1, collate_fn=_collate)
    model = _ToyModel(dim=8)
    targets = {"l1.weight": model.l1.weight, "l2.weight": model.l2.weight}

    single, expected_indices = ks.video_gradients(
        model, loader, targets, torch.device("cpu"), ratio,
        accum_mode="gpu_hook", num_workers=0, log_every=0, move_batch_fn=_move_batch,
    )

    combined = {name: torch.zeros_like(t) for name, t in single.items()}
    covered = []
    for rank in range(world_size):
        covered.extend(ks._shard_indices(expected_indices, rank, world_size))
        part, idx = ks.video_gradients(
            model, loader, targets, torch.device("cpu"), ratio,
            rank=rank, world_size=world_size, return_sum=True,
            accum_mode="gpu_hook", num_workers=0, log_every=0, move_batch_fn=_move_batch,
        )
        assert idx == expected_indices
        for name in targets:
            combined[name].add_(part[name])

    assert sorted(covered) == sorted(expected_indices)
    assert len(covered) == len(expected_indices)
    for name in targets:
        combined[name].div_(float(len(expected_indices)))
        assert torch.allclose(combined[name], single[name], atol=1e-6, rtol=1e-5)


def test_video_gradients_bfloat16_weights_match_reference():
    dataset = _ToyVideoDataset(9, dim=8)
    loader = DataLoader(dataset, batch_size=1, collate_fn=_collate)
    model = _ToyModel(dim=8).to(dtype=torch.bfloat16)
    targets = {"l1.weight": model.l1.weight, "l2.weight": model.l2.weight}
    indices = torch.linspace(0, len(dataset) - 1, max(1, int(len(dataset) * 0.8))).long().tolist()

    def _move_bf16(batch, device):
        return {k: v.to(device=device, dtype=torch.bfloat16) for k, v in batch.items()}

    # Reference running mean on bfloat16 weights
    ref = {}
    model.requires_grad_(False).train()
    for p in targets.values():
        p.requires_grad_(True)
    for count, idx in enumerate(indices, 1):
        sample = _move_bf16(_collate([dataset[idx]]), torch.device("cpu"))
        model(**sample).loss.backward()
        for name, p in targets.items():
            cur = p.grad.detach().to(device="cpu", dtype=torch.float32)
            ref[name] = cur if count == 1 else ref[name].mul_((count - 1) / count).add_(cur, alpha=1 / count)
        model.zero_grad(set_to_none=True)

    for mode in ("cpu", "gpu", "gpu_hook"):
        got, _ = ks.video_gradients(
            model, loader, targets, torch.device("cpu"), 0.8,
            accum_mode=mode, num_workers=0, log_every=0, move_batch_fn=_move_bf16,
        )
        for name in targets:
            assert got[name].dtype == torch.float32
            assert torch.allclose(got[name], ref[name], atol=1e-5, rtol=1e-4), f"bf16 mismatch in mode={mode}"


def test_gpu_hook_still_detects_missing_gradient():
    dataset = _ToyVideoDataset(4, dim=8)
    loader = DataLoader(dataset, batch_size=1, collate_fn=_collate)
    model = _ToyModel(dim=8, drop_second_grad=True)
    targets = {"l1.weight": model.l1.weight, "l2.weight": model.l2.weight}
    with pytest.raises(RuntimeError, match="No native video gradient for l2.weight"):
        ks.video_gradients(
            model, loader, targets, torch.device("cpu"), 0.5,
            accum_mode="gpu_hook", num_workers=0, log_every=0, move_batch_fn=_move_batch,
        )


def test_resolve_accum_mode_vram_thresholds(monkeypatch):
    monkeypatch.delenv("MCITLIB_KEEP_SUBSPACE_ACCUM", raising=False)
    p = torch.nn.Parameter(torch.zeros(1024, 1024))  # 4 MiB fp32
    targets = {"w": p}
    cuda_dev = torch.device("cuda:0")

    expected_high_vram = "gpu_hook" if hasattr(p, "register_post_accumulate_grad_hook") else "gpu"
    with patch("torch.cuda.mem_get_info", return_value=(80 * 1024**3, 96 * 1024**3)):
        assert ks._resolve_accum_mode(targets, cuda_dev, "auto") == expected_high_vram

    # Low free VRAM (8 GiB < 12 GiB headroom) -> cpu fallback
    with patch("torch.cuda.mem_get_info", return_value=(8 * 1024**3, 24 * 1024**3)):
        assert ks._resolve_accum_mode(targets, cuda_dev, "auto") == "cpu"

    # Env override respected
    monkeypatch.setenv("MCITLIB_KEEP_SUBSPACE_ACCUM", "cpu")
    with patch("torch.cuda.mem_get_info", return_value=(80 * 1024**3, 96 * 1024**3)):
        assert ks._resolve_accum_mode(targets, cuda_dev, "auto") == "cpu"


def test_resolve_world_size_scales_and_respects_weights(monkeypatch):
    monkeypatch.delenv("MCITLIB_KEEP_SUBSPACE_MAX_GPUS", raising=False)
    with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.device_count", return_value=4):
        assert ks._resolve_world_size("weights") == 1
        assert ks._resolve_world_size("fixed") == 4
        assert ks._resolve_world_size("energy") == 4
        assert ks._resolve_world_size("fixed", max_gpus=2) == 2

    with patch("torch.cuda.is_available", return_value=True), patch("torch.cuda.device_count", return_value=8):
        assert ks._resolve_world_size("fixed") == 8
        monkeypatch.setenv("MCITLIB_KEEP_SUBSPACE_MAX_GPUS", "4")
        assert ks._resolve_world_size("fixed") == 4


def _gloo_all_reduce_worker(rank: int, world_size: int, rdzv_file: str, out_file: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rdzv_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        dataset = _ToyVideoDataset(9, dim=8)
        loader = DataLoader(dataset, batch_size=1, collate_fn=_collate)
        model = _ToyModel(dim=8)
        targets = {"l2.weight": model.l2.weight, "l1.weight": model.l1.weight}  # intentionally unsorted order
        target_order = list(targets.keys())
        local_sums, indices = ks.video_gradients(
            model, loader, targets, torch.device("cpu"), 0.8,
            rank=rank, world_size=world_size, return_sum=True,
            accum_mode="gpu_hook", num_workers=0, log_every=0, move_batch_fn=_move_batch,
        )
        means = ks._all_reduce_means(
            local_sums, torch.device("cpu"), len(indices), rank, target_order=target_order
        )
        dist.barrier()
        if rank == 0:
            torch.save({"means": means, "order": list(means.keys()), "indices": indices}, out_file)
    finally:
        dist.destroy_process_group()


def test_distributed_file_rdzv_all_reduce_matches_single_process(tmp_path: Path):
    rdzv_file = str(tmp_path / "rdzv")
    out_file = str(tmp_path / "reduced.pt")
    mp.spawn(_gloo_all_reduce_worker, args=(2, rdzv_file, out_file), nprocs=2, join=True)

    payload = torch.load(out_file, map_location="cpu")
    dataset = _ToyVideoDataset(9, dim=8)
    loader = DataLoader(dataset, batch_size=1, collate_fn=_collate)
    model = _ToyModel(dim=8)
    targets = {"l2.weight": model.l2.weight, "l1.weight": model.l1.weight}
    ref, ref_indices = ks.video_gradients(
        model, loader, targets, torch.device("cpu"), 0.8,
        accum_mode="cpu", num_workers=0, log_every=0, move_batch_fn=_move_batch,
    )
    assert payload["order"] == ["l2.weight", "l1.weight"]
    assert payload["indices"] == ref_indices
    for name in targets:
        assert torch.allclose(payload["means"][name], ref[name], atol=1e-6, rtol=1e-5)


def test_save_subspace_atomic_and_no_overwrite(tmp_path: Path):
    out = tmp_path / "subspace.pt"
    result = {"w": torch.ones(2, 4, dtype=torch.bfloat16)}
    ks._save_subspace(out, result, "fixed", [0, 2, 4], 0.99)
    loaded = torch.load(out, map_location="cpu")
    assert loaded["source"] == "fixed"
    assert loaded["data_indices"] == [0, 2, 4]
    assert loaded["rank_info"] == {"w": 2}
    assert loaded["energy_threshold"] == 0.99
    with pytest.raises(FileExistsError):
        ks._save_subspace(out, result, "fixed", [0, 2, 4], 0.99)
    assert not list(tmp_path.glob("*.partial.*"))


def test_launch_distributed_stops_siblings_on_failure(tmp_path: Path):
    class _FakeProc:
        def __init__(self, rc):
            self._rc = rc
            self.terminated = False

        def poll(self):
            return self._rc

        def terminate(self):
            self.terminated = True
            self._rc = -15

        def wait(self, timeout=None):
            return self._rc

        def kill(self):
            self._rc = -9

    created = []

    def _factory(cmd, env=None):
        rc = 1 if len(created) == 0 else None
        p = _FakeProc(rc)
        created.append((cmd, p))
        return p

    with pytest.raises(RuntimeError, match="failed with exit code 1"):
        ks._launch_distributed(2, tmp_path / "out.pt", popen_factory=_factory)

    assert len(created) == 2
    assert created[1][1].terminated is True
    assert "--worker-rank" in created[0][0]
    assert "--worker-world-size" in created[0][0]
    assert "--rdzv-file" in created[0][0]

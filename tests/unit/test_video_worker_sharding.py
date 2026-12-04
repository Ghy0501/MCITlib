# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Unit tests for multi-GPU sharded inference helpers in mcitlib.backbones.video.worker."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mcitlib.backbones.video import worker


def test_visible_gpu_ids_parsing(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert worker._visible_gpu_ids() == []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert worker._visible_gpu_ids() == []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert worker._visible_gpu_ids() == ["0"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", " 0, 1, 2, 3 ")
    assert worker._visible_gpu_ids() == ["0", "1", "2", "3"]


@pytest.mark.parametrize(
    ("total", "num_chunks"),
    [(2000, 2), (2000, 4), (7, 3), (2, 2), (1, 1)],
)
def test_shard_bounds_disjoint_contiguous(total: int, num_chunks: int):
    covered = []
    for idx in range(num_chunks):
        start, end = worker._shard_bounds(total, num_chunks, idx)
        assert 0 <= start <= end <= total
        if idx == 0:
            assert start == 0
        else:
            prev_end = worker._shard_bounds(total, num_chunks, idx - 1)[1]
            assert start == prev_end
        covered.extend(range(start, end))
    assert covered == list(range(total))


def _make_args(tmp_path, questions_path, answers_path, pred_path):
    return SimpleNamespace(
        backbone="videollama2",
        method="lora_ft",
        method_options=None,
        worker_seed=42,
        router=False,
        merged=False,
        base=str(tmp_path / "base"),
        checkpoint=str(tmp_path / "ckpt"),
        media=str(tmp_path / "media"),
        questions=str(questions_path),
        answers=str(answers_path),
        predictions=str(pred_path),
        num_chunks=1,
        chunk_idx=0,
        log_every=25,
    )


@pytest.mark.parametrize("gpu_ids", [["0", "1"], ["0", "1", "2", "3"]])
def test_run_sharded_generate_merges_in_exact_order(tmp_path, gpu_ids):
    n = 10
    questions = [{"question_id": f"q{i}", "video_name": f"v{i}", "question": f"Q{i}?"} for i in range(n)]
    question_keys = [(str, q["question_id"]) for q in questions]
    q_path = tmp_path / "q.json"
    a_path = tmp_path / "a.json"
    out_path = tmp_path / "out" / "predictions.jsonl"
    q_path.write_text(json.dumps(questions), encoding="utf-8")
    a_path.write_text(json.dumps([{"question_id": f"q{i}", "answer": f"A{i}"} for i in range(n)]), encoding="utf-8")
    args = _make_args(tmp_path, q_path, a_path, out_path)
    args.max_new_tokens = 32

    launched = []

    class FakeProc:
        def __init__(self, cmd, env):
            self.cmd = cmd
            self.env = env
            self._rc = 0
            launched.append(self)

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            pred_out = self.cmd[self.cmd.index("--predictions") + 1]
            chunks = int(self.cmd[self.cmd.index("--num-chunks") + 1])
            idx = int(self.cmd[self.cmd.index("--chunk-idx") + 1])
            start, end = worker._shard_bounds(n, chunks, idx)
            with open(pred_out, "w", encoding="utf-8") as handle:
                for row_idx in range(start, end):
                    row = {"id": f"q{row_idx}", "question_id": f"q{row_idx}", "question": f"Q{row_idx}?", "answer": f"A{row_idx}", "pred": f"P{row_idx}"}
                    handle.write(json.dumps(row) + "\n")
            return self._rc

    worker._run_sharded_generate(args, questions, question_keys, gpu_ids, popen_factory=FakeProc)

    assert len(launched) == len(gpu_ids)
    assert all(p.cmd[p.cmd.index("--max-new-tokens") + 1] == "32" for p in launched)
    assert [p.env["CUDA_VISIBLE_DEVICES"] for p in launched] == gpu_ids
    assert out_path.is_file()
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert [r["question_id"] for r in rows] == [f"q{i}" for i in range(n)]
    assert [r["pred"] for r in rows] == [f"P{i}" for i in range(n)]
    leftovers = list(out_path.parent.glob("*.chunk*")) + list(out_path.parent.glob("*.partial*"))
    assert leftovers == []


def test_run_sharded_generate_cleans_up_on_shard_failure(tmp_path):
    n = 6
    questions = [{"question_id": f"q{i}", "video_name": f"v{i}", "question": f"Q{i}?"} for i in range(n)]
    question_keys = [(str, q["question_id"]) for q in questions]
    q_path = tmp_path / "q.json"
    a_path = tmp_path / "a.json"
    out_path = tmp_path / "out" / "predictions.jsonl"
    q_path.write_text(json.dumps(questions), encoding="utf-8")
    a_path.write_text(json.dumps([{"question_id": f"q{i}", "answer": f"A{i}"} for i in range(n)]), encoding="utf-8")
    args = _make_args(tmp_path, q_path, a_path, out_path)

    procs = []

    class FailFirstProc:
        def __init__(self, cmd, env):
            self.cmd = cmd
            self.env = env
            self.idx = int(cmd[cmd.index("--chunk-idx") + 1])
            self.terminated = False
            self._rc = None
            procs.append(self)

        def poll(self):
            return self._rc

        def terminate(self):
            self.terminated = True
            self._rc = -15

        def kill(self):
            self._rc = -9

        def wait(self, timeout=None):
            if self.idx == 0:
                self._rc = 1
                return 1
            return self._rc if self._rc is not None else 0

    with pytest.raises(RuntimeError, match="Inference shard 0/2 failed"):
        worker._run_sharded_generate(args, questions, question_keys, ["0", "1"], popen_factory=FailFirstProc)

    assert len(procs) == 2
    assert procs[1].terminated is True
    assert not out_path.exists()
    leftovers = list(out_path.parent.glob("*.chunk*")) + list(out_path.parent.glob("*.partial*"))
    assert leftovers == []

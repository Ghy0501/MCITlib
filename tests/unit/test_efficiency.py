# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Unit and integration tests for wall-clock, GPU-hour, and throughput efficiency telemetry."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from mcitlib.backbones.video.general import build_general_video_plan
from mcitlib.backbones.video.workflow import build_cl_vista_plan
from mcitlib.cli import main as cli_main
from mcitlib.config.schema import Command
from mcitlib.eval.efficiency import (
    classify_step,
    efficiency_from_run_dirs,
    infer_step_gpu_count,
    parse_trainer_metrics_from_log,
    summarize_step_markers,
)
from mcitlib.paths import PathResolver
from mcitlib.registry import METHODS
from mcitlib.runner import build_sequence_commands, execute_commands


def _marker(
    *,
    step_id: str,
    index: int,
    command: dict,
    started_at: str,
    finished_at: str,
    status: str = "completed",
    duration_seconds: float | None = None,
    log: str = "",
) -> dict:
    return {
        "id": step_id,
        "index": index,
        "status": status,
        "return_code": 0 if status == "completed" else 1,
        "command": command,
        "executed_argv": command["argv"],
        "log": log,
        "started_at": started_at,
        "finished_at": finished_at,
        **({"duration_seconds": duration_seconds} if duration_seconds is not None else {}),
    }


def test_classify_all_17_methods_image_and_video(repo_root: Path, tmp_path: Path) -> None:
    # Planning needs only public path defaults, not an ignored developer config.
    resolver = PathResolver.from_file(repo_root / "configs/paths.example.yaml", repo_root=repo_root)
    for spec in METHODS:
        seqs = ("train", "router") if spec.id == "mrlora" else ("train",)
        for seq in seqs:
            cmds = build_sequence_commands(
                repo_root / "configs", "llava", spec.id, "mllm_dcl",
                paths=resolver, sequence=seq, gpus="0,1,2,3", num_chunks=4,
            )
            for cmd in cmds:
                cmd_dict = cmd.as_dict()
                phase, _, uses_gpu = classify_step(cmd_dict)
                assert phase in {"train", "train_aux", "eval_infer", "eval_post"}, (spec.id, seq, cmd_dict)
                gpu_count, _ = infer_step_gpu_count(cmd_dict, None, uses_gpu)
                if phase == "eval_post":
                    assert uses_gpu is False and gpu_count == 0
                elif phase in {"train", "eval_infer"}:
                    assert uses_gpu is True and gpu_count >= 1

    # General image
    gcmds = build_sequence_commands(
        repo_root / "configs", "llava", "lora_ft", "general",
        paths=resolver, only_eval=True, task_id=5, source_benchmark="mllm_dcl", gpus="0,1,2,3", num_chunks=4,
    )
    gphases = [classify_step(c.as_dict())[0] for c in gcmds]
    assert set(gphases) == {"eval_infer", "eval_post"}

    # Synthetic video node for all 17 CL-VISTA methods + general_video
    tasks = {}
    for domain in ("counting", "space", "traffic", "movie", "gui", "science", "sports", "star"):
        tasks[domain] = {
            "full": {
                "train_path": str(tmp_path / f"{domain}_train.json"),
                "test_q_path": str(tmp_path / f"{domain}_q.json"),
                "test_a_path": str(tmp_path / f"{domain}_a.json"),
                "router_path": str(tmp_path / f"{domain}_router.json"),
                "replay_path": str(tmp_path / f"{domain}_replay.json"),
            }
        }
    node = {
        "checkpoints": str(tmp_path / "ckpts"),
        "results": str(tmp_path / "results"),
        "media": str(tmp_path / "media"),
        "general_media_root": str(tmp_path / "data"),
        "auxiliary_clip": str(tmp_path / "clip"),
        "models": {
            "videollava": {
                "model_view": str(tmp_path / "vl"),
                "towers": {"mm_video_tower": str(tmp_path / "vt")},
            }
        },
        "tasks": tasks,
    }
    for spec in METHODS:
        vcmds = build_cl_vista_plan(
            repo_root / "configs", node, "videollava", spec.id, "full", "run1",
            gpu_count=2, judge_directory=tmp_path / "judge", skip_score=False,
        )
        for cmd in vcmds:
            # Mirror video/cli.py assigning CUDA_VISIBLE_DEVICES to non-deepspeed steps
            cmd_dict = cmd.as_dict()
            if cmd_dict["argv"][0] != "deepspeed":
                cmd_dict["env"]["CUDA_VISIBLE_DEVICES"] = "0,1"
            phase, _, uses_gpu = classify_step(cmd_dict)
            assert phase in {"train", "train_aux", "eval_infer", "eval_post"}, (spec.id, cmd_dict)
            gpu_count, _ = infer_step_gpu_count(cmd_dict, None, uses_gpu)
            if phase == "eval_post":
                # Crucially includes score AND mrlora's CPU router_join despite CUDA_VISIBLE_DEVICES="0,1"!
                assert uses_gpu is False and gpu_count == 0, (spec.id, cmd_dict)
            elif phase == "train_aux" and cmd_dict["kind"] in {"octopus_first_copy", "octopus_budget", "octopus_cleanup"}:
                assert uses_gpu is False and gpu_count == 0

    gvcmds = build_general_video_plan(
        repo_root / "configs", node, "videollava", "lora_ft", "full", "run1",
        after_task=8, gpu_count=2, judge_directory=tmp_path / "judge", skip_score=False,
    )
    assert [classify_step(c.as_dict())[0] for c in gvcmds] == [
        "eval_infer", "eval_post", "eval_infer", "eval_post",
        "eval_infer", "eval_post", "eval_infer", "eval_post",
        "eval_infer", "eval_post",
    ]


@pytest.mark.parametrize(("sequence", "tag", "subphase"), [
    ("train", "mrlora_ucit_expert_inference", "eval_infer_core"),
    ("router", "mrlora_ucit_router_inference", "eval_infer_router"),
    ("train", "mrlora_dcl_expert_inference", "eval_infer_core"),
])
def test_repaired_prediction_shards_recover_legacy_cpu_markers(tmp_path, sequence, tag, subphase):
    answers = tmp_path / "2_1.jsonl"
    answers.write_text('{"id": 1}\n')
    cmd = {"kind": "eval", "argv": ["python", "model.py", "--question-file", "q.json", "--answers-file", str(answers)],
           "metadata": {"validation_fix": tag}, "sequence": sequence, "env": {"CUDA_VISIBLE_DEVICES": "1"}}
    assert classify_step(cmd) == ("eval_infer", subphase, True)
    marker = _marker(step_id="shard", index=0, command=cmd, started_at="2026-12-01T00:00:00Z",
                     finished_at="2026-12-01T00:01:00Z", duration_seconds=60)
    marker.update(gpu_count=0, gpu_count_source="cpu_step")
    totals = summarize_step_markers([marker])["totals"]
    assert totals["eval_samples"] == 1 and totals["eval_infer_wall_seconds"] == 60
    assert totals["eval_infer_gpu_hours"] == pytest.approx(1 / 60, abs=0.0001)


def test_parallel_union_resumed_waves_and_dedup(tmp_path: Path) -> None:
    log_t1 = tmp_path / "train1.log"
    log_t1.write_text("{'train_runtime': 90.0, 'train_samples_per_second': 20.0, 'train_steps_per_second': 1.0, 'epoch': 1.0}\n")
    ans0 = tmp_path / "chunk_0.jsonl"
    ans1 = tmp_path / "chunk_1.jsonl"
    ans0.write_text('{"q": 1}\n{"q": 2}\n')
    ans1.write_text('{"q": 3}\n{"q": 4}\n{"q": 5}\n')

    # Failed attempt at 100s MUST be excluded; retried completed train took 120s on 4 GPUs.
    train_cmd = {"argv": ["deepspeed", "--include", "localhost:0,1,2,3", "train.py"], "env": {}, "kind": "train", "task_id": 1, "sequence": "train", "metadata": {}}
    # Parallel chunk group split across two resumed waves separated by 10 hours:
    # Wave 1 chunk 0: [0, 30] (30s); Wave 2 chunk 1 (10h later): [36000, 36045] (45s).
    # Wall time must be max wave = 45s (NOT 36045s gap, NOT 75s sum); GPU seconds = 30*1 + 45*1 = 75s.
    pg = "train:1:ds1"
    c0 = {"argv": ["python", "-m", "mcitlib.backbones.llava.eval_runners.entry", "mcitlib.backbones.llava.eval_runners.coin.model_ai2d", "--answers-file", str(ans0)], "env": {"CUDA_VISIBLE_DEVICES": "0"}, "kind": "eval", "task_id": 1, "sequence": "train", "metadata": {"parallel_group": pg}}
    c1 = {"argv": ["python", "-m", "mcitlib.backbones.llava.eval_runners.entry", "mcitlib.backbones.llava.eval_runners.coin.model_ai2d", "--answers-file", str(ans1)], "env": {"CUDA_VISIBLE_DEVICES": "1"}, "kind": "eval", "task_id": 1, "sequence": "train", "metadata": {"parallel_group": pg}}
    merge_cmd = {"argv": ["python", "-m", "mcitlib.eval.chunks", "merge", "--output", str(tmp_path / "merge.jsonl")], "env": {}, "kind": "eval", "task_id": 1, "sequence": "train", "metadata": {"merge_chunks": True}}

    markers = [
        _marker(step_id="t1", index=0, command=train_cmd, status="failed", started_at="2026-11-29T00:00:00+00:00", finished_at="2026-11-29T00:01:40+00:00", duration_seconds=100.0),
        _marker(step_id="t1", index=0, command=train_cmd, status="completed", started_at="2026-11-29T00:05:00+00:00", finished_at="2026-11-29T00:07:00+00:00", duration_seconds=120.0, log=str(log_t1)),
        _marker(step_id="e0", index=1, command=c0, status="completed", started_at="2026-11-29T01:00:00+00:00", finished_at="2026-11-29T01:00:30+00:00", duration_seconds=30.0),
        _marker(step_id="e1", index=2, command=c1, status="completed", started_at="2026-11-29T11:00:00+00:00", finished_at="2026-11-29T11:00:45+00:00", duration_seconds=45.0),
        _marker(step_id="m1", index=3, command=merge_cmd, status="completed", started_at="2026-11-29T11:00:45+00:00", finished_at="2026-11-29T11:00:47+00:00", duration_seconds=2.0),
    ]
    res = summarize_step_markers(markers, expected_steps=4, gpu_model_override="NVIDIA H20")
    comp = res["completeness"]
    tot = res["totals"]
    assert comp["completed_steps"] == 4
    assert comp["complete"] is True
    assert comp["failed_attempts_excluded"] == 1
    assert comp["split_parallel_groups"] == 1
    assert tot["train_wall_seconds"] == pytest.approx(120.0)
    assert tot["trainer_runtime_seconds"] == pytest.approx(90.0)
    assert tot["train_startup_save_overhead_seconds"] == pytest.approx(30.0)
    assert tot["train_samples_per_second"] == pytest.approx(20.0)
    assert tot["train_samples_per_gpu_second"] == pytest.approx(5.0)
    assert tot["train_gpu_hours"] == pytest.approx((120.0 * 4) / 3600.0, abs=1e-4)
    assert tot["eval_infer_wall_seconds"] == pytest.approx(45.0)
    assert tot["eval_infer_gpu_hours"] == pytest.approx(75.0 / 3600.0, abs=1e-4)
    assert tot["eval_samples"] == 5
    assert tot["eval_samples_per_second"] == pytest.approx(5.0 / 45.0, abs=1e-3)
    assert tot["eval_samples_per_gpu_second"] == pytest.approx(5.0 / 75.0, abs=1e-3)
    assert tot["eval_ms_per_sample"] == pytest.approx(45000.0 / 5.0, abs=1e-3)
    assert tot["eval_gpu_ms_per_sample"] == pytest.approx(75000.0 / 5.0, abs=1e-3)
    assert tot["eval_post_wall_seconds"] == pytest.approx(2.0)
    assert res["final_stage_eval"]["task_id"] == 1
    assert parse_trainer_metrics_from_log(log_t1)["train_steps_per_second"] == pytest.approx(1.0)


def test_execute_commands_writes_summary_persists_steps_and_cli_works(tmp_path: Path, capsys) -> None:
    ans0 = tmp_path / "preds_0.jsonl"
    ans1 = tmp_path / "preds_1.jsonl"
    eff_out = tmp_path / "results/eff/efficiency_summary.json"
    run_dir = tmp_path / "logs/run"
    commands = [
        Command(
            argv=[sys.executable, "-c", "import time; time.sleep(0.05); print(\"{'train_runtime': 0.04, 'train_samples_per_second': 25.0, 'epoch': 1.0}\")"],
            kind="train", task_id=1, env={"CUDA_VISIBLE_DEVICES": "0,1"},
        ),
        Command(
            argv=[sys.executable, "-c", f"import time, pathlib; time.sleep(0.05); pathlib.Path({str(ans0)!r}).write_text('{{\"id\":1}}\\n{{\"id\":2}}\\n')"],
            kind="generate", task_id=1, env={"CUDA_VISIBLE_DEVICES": "0"},
            metadata={"parallel_group": "g1"},
        ),
        Command(
            argv=[sys.executable, "-c", f"import time, pathlib; time.sleep(0.02); pathlib.Path({str(ans1)!r}).write_text('{{\"id\":3}}\\n')"],
            kind="generate", task_id=1, env={"CUDA_VISIBLE_DEVICES": "1"},
            metadata={"parallel_group": "g1"},
        ),
    ]
    # Add --predictions flags cleanly via small wrapper args after -c? Better: pass as python args after -c script:
    commands[1].argv.extend(["--predictions", str(ans0)])
    commands[2].argv.extend(["--predictions", str(ans1)])

    execute_commands(
        commands, run_dir, repo_root=tmp_path,
        efficiency_output=eff_out,
        efficiency_context={"backbone": "llava", "method": "lora_ft", "benchmark": "mllm_dcl"},
        persist_step_records=True,
    )
    assert (run_dir / ".mcitlib/efficiency_summary.json").is_file()
    assert eff_out.is_file()
    assert eff_out.with_suffix(".steps.json").is_file()
    payload = json.loads(eff_out.read_text())
    assert payload["completeness"]["completed_steps"] == 3
    assert payload["totals"]["eval_samples"] == 3
    assert payload["totals"]["train_samples_per_second"] == pytest.approx(25.0)

    # Simulate ephemeral /tmp log deletion + resume: persisted steps JSON still yields identical summary
    for p in (run_dir / ".mcitlib/steps").glob("*.json"):
        p.unlink()
    recomputed = efficiency_from_run_dirs([run_dir], extra_steps_files=[eff_out.with_suffix(".steps.json")])
    assert recomputed["completeness"]["completed_steps"] == 3

    # CLI test: markdown output from eff_out JSON (with steps snapshot alongside)
    md_out = tmp_path / "eff.md"
    rc = cli_main(["efficiency", "--run-dir", str(eff_out), "--format", "markdown", "--markdown", str(md_out)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "| Method | Steps |" in stdout and "| lora_ft | 3/3 |" in stdout
    assert "\u00b7" not in stdout
    assert md_out.is_file()


def test_metrics_include_efficiency_and_all_methods_cli(tmp_path: Path, capsys, monkeypatch) -> None:
    import mcitlib.paths as paths_mod
    monkeypatch.setattr(paths_mod, "repo_root", lambda: tmp_path)
    # Build minimal fake repo paths.yaml, completed metrics matrix, and run step markers
    paths_yaml = tmp_path / "paths.yaml"
    paths_yaml.write_text(
        f"""model_root: {tmp_path}/models
data_root: {tmp_path}/data
ckpt_root: {tmp_path}/ckpts
results_root: {tmp_path}/results
logs_root: {tmp_path}/logs
""",
        encoding="utf-8",
    )
    res_dir = tmp_path / "results/llava/lora_ft/DCL"
    res_dir.mkdir(parents=True)
    (res_dir / "matrix.json").write_text(
        json.dumps({
            "tasks": ["RS", "Med", "AD", "Sci", "Fin"],
            "matrix": [
                [80.0],
                [75.0, 70.0],
                [74.0, 69.0, 68.0],
                [73.0, 68.0, 67.0, 66.0],
                [72.0, 67.0, 66.0, 65.0, 64.0],
            ],
        }),
        encoding="utf-8",
    )
    steps_dir = tmp_path / "logs/mllm_dcl/llava/lora_ft/.mcitlib/steps"
    steps_dir.mkdir(parents=True)
    train_cmd = {"argv": ["deepspeed", "--include", "localhost:0,1", "train.py"], "env": {}, "kind": "train", "task_id": 1, "sequence": "train", "metadata": {}}
    (steps_dir / "t1.json").write_text(json.dumps(_marker(
        step_id="t1", index=0, command=train_cmd,
        started_at="2026-11-29T00:00:00+00:00", finished_at="2026-11-29T00:10:00+00:00", duration_seconds=600.0,
    )))

    rc1 = cli_main([
        "metrics", "--paths", str(paths_yaml), "--backbone", "llava", "--method", "lora_ft",
        "--benchmark", "mllm_dcl", "--include-efficiency",
    ])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["metrics"]["maa"] > 0
    assert out1["efficiency"]["totals"]["train_wall_seconds"] == 600.0
    assert out1["efficiency"]["totals"]["train_gpu_hours"] == pytest.approx(1200.0 / 3600.0, abs=1e-4)

    rc2 = cli_main([
        "efficiency", "--paths", str(paths_yaml), "--backbone", "llava",
        "--benchmark", "mllm_dcl", "--all-methods", "--format", "markdown",
    ])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "| Method | Steps |" in out2 and "| MFT | MFN | MAA | BWT |" in out2 and "| lora_ft | 1 |" in out2

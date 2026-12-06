# SPDX-License-Identifier: Apache-2.0
"""Isolated image UCIT T1/T2 comparison on one node with two GPUs."""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mcitlib.paths import PathResolver, process_env  # noqa: E402 (allow direct script execution)
from mcitlib.runner import build_sequence_commands  # noqa: E402


def option(argv, flag):
    return argv[argv.index(flag) + 1]


def set_option(argv, flag, value):
    if flag in argv:
        argv[argv.index(flag) + 1] = str(value)
    else:
        argv.extend([flag, str(value)])


def read_json(path):
    return json.loads(path.read_text())


def plans(paths, work, backbone="llava"):
    def plan(task, gpus):
        return build_sequence_commands(ROOT / "configs", backbone, "dgg", "ucit",
                                       paths=paths, task_id=task, gpus=gpus)

    t1_train = next(c for c in plan(1, "0") if c.kind == "train")
    t2_train = next(c for c in plan(2, "0,1") if c.kind == "train")

    def sample_subset(filename, folder, count, target_name):
        rows = read_json(Path(filename))
        sample = random.Random(1993).sample(rows, min(count, len(rows)))
        for row in sample:
            images = row.get("image", [])
            for image in [images] if isinstance(images, str) else images:
                if not (Path(folder) / image).is_file():
                    raise FileNotFoundError(Path(folder) / image)
        target = work / target_name
        target.write_text(json.dumps(sample))
        return str(target)

    t1_subset = sample_subset(
        option(t1_train.argv, "--data_path"), option(t1_train.argv, "--image_folder"), 128, "t1-subset.json"
    )
    t2_subset = sample_subset(
        option(t2_train.argv, "--data_path"), option(t2_train.argv, "--image_folder"), 384, "t2-replay-subset.json"
    )
    result = {}
    for name, task, gpus, steps in (("anchor", 1, "0", 2), ("two", 2, "0,1", 6),
                                    ("resume", 2, "0,1", 6), ("single", 2, "0", 6)):
        train = next(c for c in plan(task, gpus) if c.kind == "train")
        for key, val in {
            "--output_dir": work / name, "--data_path": t1_subset if task == 1 else t2_subset,
            "--max_steps": steps, "--save_strategy": "steps", "--save_steps": 3,
            "--dataloader_num_workers": 2, "--logging_dir": work / name / "logs",
        }.items():
            set_option(train.argv, key, val)
        if task == 2:
            set_option(train.argv, "--dgg_history_model_path", work / "anchor")
            set_option(train.argv, "--dgg_probability", "0.5")
        if name == "resume":
            set_option(train.argv, "--dgg_resume_from_checkpoint", work / "two" / "checkpoint-3")
        world = len(gpus.split(","))
        assert option(train.argv, "--include") == f"localhost:{gpus}"
        assert int(option(train.argv, "--per_device_train_batch_size")) == 4
        assert int(option(train.argv, "--gradient_accumulation_steps")) == 16 // world
        result[name] = train
    return result


def compare_final_weights(work):
    import torch
    largest = 0.
    for name in ("adapter_model.bin", "non_lora_trainables.bin"):
        left = torch.load(work / "two" / name, map_location="cpu")
        right = torch.load(work / "resume" / name, map_location="cpu")
        if not left or set(left) != set(right):
            raise ValueError(f"Incomplete weight sets in {name}")
        for key, tensor in left.items():
            a, b = tensor.float(), right[key].float()
            is_low_prec = tensor.dtype in (torch.bfloat16, torch.float16)
            atol = 5e-4 if is_low_prec else 1e-6
            rtol = 1e-2 if is_low_prec else 1e-3
            torch.testing.assert_close(a, b, rtol=rtol, atol=atol, msg=lambda msg: key + " " + msg)
            largest = max(largest, (a - b).abs().max().item())
    return largest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("llava", "internvl"), default="llava")
    parser.add_argument("--paths", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="A new, dedicated directory")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    paths = PathResolver.from_file(args.paths, repo_root=ROOT)
    paths = PathResolver(replace(paths.paths, ckpt_root=work / "ckpts", results_root=work / "results"))
    commands = plans(paths, work, args.backbone)
    (work / "commands.json").write_text(json.dumps({k: c.argv for k, c in commands.items()}, indent=2))
    if args.prepare_only:
        print("Verified data and commands", work, flush=True)
        return
    import torch
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Allocate two visible GPUs on a single node")
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                "NODE_RANK", "OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_RANK", "OMPI_COMM_WORLD_LOCAL_RANK"):
        os.environ.pop(key, None)
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    report = {}
    def record():
        (work / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    for world in (2, 1):
        argv = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}",
                str(ROOT / "tools/dev/dgg_zero2_probe.py")]
        rc = subprocess.run(argv, cwd=ROOT, env=process_env({}, ROOT)).returncode
        report[f"numerical_{world}gpu_exit"] = rc
        record()
        if world == 2 and rc:
            raise RuntimeError("Two-rank ZeRO-2 numerical probe failed")
    for name, command in commands.items():
        if name == "resume":
            (work / name).mkdir()
            shutil.copy2(work / "two/dgg_reference.json", work / name / "dgg_reference.json")
        print("Starting", name, flush=True)
        subprocess.run(command.argv, cwd=command.cwd, env=process_env(command.env, ROOT), check=True)
        state = read_json(work / name / "trainer_state.json")
        evidence = read_json(work / name / "dgg_guidance.json")
        assert state["global_step"] == state["max_steps"] == (2 if name == "anchor" else 6)
        timing = next(e for e in reversed(state["log_history"]) if "train_runtime" in e)
        report[name] = {"trainer_seconds": timing["train_runtime"], "guidance": evidence,
                        "samples_per_second": timing["train_samples_per_second"]}
        record()
        if name == "two":
            assert evidence.get("guidance_mode") == "optimizer_step"
            assert evidence["optimizer_steps"] == 6
            assert evidence["bernoulli_successes"] > 0
            assert evidence["gradient_tensors_modified"] > 0
            assert len(evidence["by_rank"]) == 2
            assert all(r["optimizer_steps"] == 6 for r in evidence["by_rank"])
        if name == "single":
            assert evidence.get("guidance_mode") == "optimizer_step"
            assert evidence["optimizer_steps"] == 6
            assert evidence["bernoulli_successes"] == report["two"]["guidance"]["bernoulli_successes"]
        if name == "resume":
            assert evidence.get("guidance_mode") == "optimizer_step"
            assert evidence["optimizer_steps"] == 3
            assert all(r["optimizer_steps"] == 3 for r in evidence["by_rank"])
            report["resume_max_absolute_weight_difference"] = compare_final_weights(work)
            record()
    report["two_to_one_throughput_ratio"] = report["two"]["samples_per_second"] / report["single"]["samples_per_second"]
    record()
    if report["numerical_1gpu_exit"]:
        raise RuntimeError("Existing single-rank ZeRO-2 update differed from the serial reference")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

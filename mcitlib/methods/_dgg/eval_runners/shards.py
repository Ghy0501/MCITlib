# SPDX-License-Identifier: Apache-2.0
"""Use a registered worker's extra GPUs for DGG inference in an existing single-shard plan."""
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

from ....gpus import parse_gpus
from ....paths import repo_root


def run_registered_shards(argv):
    if "--num-chunks" not in argv or argv[argv.index("--num-chunks") + 1] != "1":
        return False
    registration = repo_root() / "logs/dgg-eval-gpus" / (socket.gethostname() + ".json")
    try:
        settings = json.loads(registration.read_text())
    except FileNotFoundError:
        return False
    output = Path(argv[argv.index("--answers-file") + 1]).expanduser().resolve()
    if not output.is_relative_to(Path(settings["results_dir"]).resolve()):
        return False
    devices = parse_gpus(settings["gpus"])
    questions = json.loads(Path(argv[argv.index("--question-file") + 1]).expanduser().read_text())
    devices = devices[:len(questions)]
    if len(devices) < 2:
        return False
    run_shards(argv, output, [q["question_id"] for q in questions], devices)
    return True


def run_shards(argv, output, question_ids, devices):
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DGG inference] GPUs={','.join(devices)} questions={len(question_ids)}", flush=True)
    with TemporaryDirectory(dir=output.parent, prefix=".dgg-inference-") as work:
        shards = [Path(work) / f"{i}.jsonl" for i in range(len(devices))]
        workers = []
        try:
            for i, (gpu, shard) in enumerate(zip(devices, shards)):
                args = argv.copy()
                args[args.index("--num-chunks") + 1] = str(len(devices))
                args[args.index("--chunk-idx") + 1] = str(i)
                args[args.index("--answers-file") + 1] = str(shard)
                cmd = [sys.executable, "-m", "mcitlib.backbones.llava.eval_runners.entry", *args]
                workers.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}))
            for proc in workers:
                if proc.wait():
                    raise subprocess.CalledProcessError(proc.returncode, proc.args)
        finally:
            for proc in workers:
                if proc.poll() is None:
                    proc.terminate()
            for proc in workers:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        merged = Path(work) / "merged.jsonl"
        width = math.ceil(len(question_ids) / len(devices))
        with merged.open("wb") as dest:
            for i, shard in enumerate(shards):
                with shard.open("rb") as rows:
                    for expected in question_ids[i * width:(i + 1) * width]:
                        line = rows.readline()
                        if not line or json.loads(line)["question_id"] != expected:
                            raise ValueError(f"Missing or out-of-order DGG prediction for {expected} in shard {i}")
                        dest.write(line if line.endswith(b"\n") else line + b"\n")
                    if rows.readline():
                        raise ValueError(f"Unexpected extra DGG prediction in shard {i}")
        os.replace(merged, output)

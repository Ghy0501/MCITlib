# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys

import pytest

from mcitlib.eval.efficiency import dgg_inference_gpu_count
from mcitlib.methods._dgg.eval_runners import shards


@pytest.fixture
def inference(tmp_path, monkeypatch):
    monkeypatch.setattr(shards, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(shards.socket, "gethostname", lambda: "worker")
    registration = tmp_path / "logs/dgg-eval-gpus/worker.json"
    registration.parent.mkdir(parents=True)
    output = tmp_path / "results" / "1_0.jsonl"
    registration.write_text(json.dumps({"gpus": "0,1", "results_dir": str(output.parent)}))
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([{"question_id": i} for i in range(5)]))
    module = "mcitlib.methods._dgg.eval_runners.model_others"
    argv = [module, "--question-file", str(questions), "--answers-file", str(output),
            "--num-chunks", "1", "--chunk-idx", "0", "--temperature", "0"]

    worker = tmp_path / "predict.py"
    worker.write_text("""
import json, math, os, sys
from pathlib import Path
get = lambda flag: sys.argv[sys.argv.index(flag) + 1]
n, i = int(get('--num-chunks')), int(get('--chunk-idx'))
gpu = os.environ['CUDA_VISIBLE_DEVICES']
assert gpu == str(i) and get('--temperature') == '0'
rows = json.loads(Path(get('--question-file')).read_text())
width = math.ceil(len(rows) / n)
part = rows[i*width:(i+1)*width]
if i and os.environ.get('SHARD_ERROR') == 'exit': sys.exit(4)
if i and os.environ.get('SHARD_ERROR') == 'order': part.reverse()
with Path(get('--answers-file')).open('w') as f:
    for row in part: f.write(json.dumps(dict(row, gpu=gpu)) + '\\n')
""")
    launch = subprocess.Popen

    def start(cmd, **kwargs):
        assert cmd[:4] == [sys.executable, "-m", "mcitlib.backbones.llava.eval_runners.entry", module]
        return launch([sys.executable, str(worker), *cmd[4:]], **kwargs)

    monkeypatch.setattr(shards.subprocess, "Popen", start)
    return argv, output


def test_registered_shards_keep_question_order(inference, tmp_path, capsys):
    argv, output = inference
    assert shards.run_registered_shards(argv)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [r["question_id"] for r in rows] == list(range(5))
    assert [r["gpu"] for r in rows] == ["0", "0", "0", "1", "1"]
    log = tmp_path / "step.log"
    log.write_text(capsys.readouterr().out)
    assert dgg_inference_gpu_count({"metadata": {"eval_target": argv[0]}}, log) == 2


@pytest.mark.parametrize("fault,error", [("exit", subprocess.CalledProcessError), ("order", ValueError)])
def test_failure_preserves_previous_predictions(inference, monkeypatch, fault, error):
    argv, output = inference
    output.parent.mkdir()
    output.write_text("previous predictions")
    monkeypatch.setenv("SHARD_ERROR", fault)
    with pytest.raises(error):
        shards.run_registered_shards(argv)
    assert output.read_text() == "previous predictions"
    assert list(output.parent.iterdir()) == [output]


def test_existing_shards_and_other_runs_are_untouched(inference, tmp_path, monkeypatch):
    argv, _ = inference
    monkeypatch.setattr(shards.socket, "gethostname", lambda: "unregistered")
    assert not shards.run_registered_shards(argv)
    monkeypatch.setattr(shards.socket, "gethostname", lambda: "worker")
    args = list(argv)
    args[args.index("--answers-file") + 1] = str(tmp_path / "other/1_0.jsonl")
    assert not shards.run_registered_shards(args)
    argv[argv.index("--num-chunks") + 1] = "2"
    assert not shards.run_registered_shards(argv)

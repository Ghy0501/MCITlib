# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Offline execution, failure-stop, and durable resume tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from mcitlib.config.schema import Command
from mcitlib.runner import execute_commands


def python_command(code: str, task_id: int = 1) -> Command:
    return Command(argv=[sys.executable, "-c", code], task_id=task_id)


def test_execute_in_order_and_resume_from_markers(tmp_path: Path) -> None:
    output = tmp_path / "order.txt"
    commands = [
        python_command(f"from pathlib import Path; Path({str(output)!r}).open('a').write('A')"),
        python_command(f"from pathlib import Path; Path({str(output)!r}).open('a').write('B')"),
    ]
    first = execute_commands(commands, tmp_path / "logs/run", repo_root=tmp_path)
    assert [item["status"] for item in first] == ["completed", "completed"]
    assert output.read_text() == "AB"
    second = execute_commands(commands, tmp_path / "logs/run", repo_root=tmp_path, resume=True)
    assert [item["status"] for item in second] == ["skipped", "skipped"]
    assert output.read_text() == "AB"
    markers = list((tmp_path / "logs/run/.mcitlib/steps").glob("*.json"))
    assert len(markers) == 2
    assert all(json.loads(path.read_text())["status"] == "completed" for path in markers)


def test_failure_stops_sequence_and_resume_keeps_completed_steps(tmp_path: Path) -> None:
    output = tmp_path / "order.txt"
    first = python_command(f"from pathlib import Path; Path({str(output)!r}).write_text('first')")
    failing = python_command("raise RuntimeError('offline failure')")
    last = python_command(f"from pathlib import Path; Path({str(output)!r}).open('a').write('last')")
    with pytest.raises(RuntimeError, match="command 1 failed"):
        execute_commands([first, failing, last], tmp_path / "logs/run", repo_root=tmp_path)
    assert output.read_text() == "first"
    statuses = sorted(path.name for path in (tmp_path / "logs/run/.mcitlib/steps").glob("*.json"))
    assert len(statuses) == 2

    succeeding = python_command("print('fixed')")
    results = execute_commands([first, succeeding, last], tmp_path / "logs/run", repo_root=tmp_path, resume=True)
    assert [item["status"] for item in results] == ["skipped", "completed", "completed"]
    assert output.read_text() == "firstlast"


def test_resume_retries_after_failed_rerun_leaves_partial_output(tmp_path: Path) -> None:
    run_dir = tmp_path / "logs" / "demo"
    output = tmp_path / "prediction.jsonl"
    failure = tmp_path / "fail"
    script = (
        "from pathlib import Path; import sys; "
        "fail = Path(sys.argv[1]).exists(); "
        "Path(sys.argv[3]).write_text('partial' if fail else 'complete'); "
        "sys.exit(int(fail))"
    )
    commands = [Command(argv=[sys.executable, "-c", script, str(failure), "--output", str(output)], kind="eval")]
    first = execute_commands(commands, run_dir, tmp_path)
    assert [item["status"] for item in first] == ["completed"]
    assert output.read_text() == "complete"

    failure.touch()
    with pytest.raises(RuntimeError, match="command 0 failed"):
        execute_commands(commands, run_dir, tmp_path)
    assert output.read_text() == "partial"

    failure.unlink()
    resumed = execute_commands(commands, run_dir, tmp_path, resume=True)
    assert [item["status"] for item in resumed] == ["completed"]
    assert output.read_text() == "complete"


def test_resume_retries_after_sigterm_interrupted_rerun(tmp_path: Path) -> None:
    import os
    import signal
    import subprocess
    import time

    run_dir = tmp_path / "logs" / "demo_sigterm"
    output = tmp_path / "prediction.jsonl"
    hang_flag = tmp_path / "hang"
    ready_flag = tmp_path / "ready"
    worker_script = (
        "from pathlib import Path; import sys, time; "
        "hang = Path(sys.argv[1]).exists(); "
        "Path(sys.argv[4]).write_text('partial' if hang else 'complete'); "
        "Path(sys.argv[2]).write_text('ready') if hang else None; "
        "time.sleep(30) if hang else None"
    )
    commands = [
        Command(
            argv=[sys.executable, "-c", worker_script, str(hang_flag), str(ready_flag), "--output", str(output)],
            kind="eval",
        )
    ]
    first = execute_commands(commands, run_dir, tmp_path)
    assert [item["status"] for item in first] == ["completed"]
    assert output.read_text() == "complete"

    # Rerun without resume in a child process group, then SIGTERM after 'partial' is written.
    hang_flag.touch()
    runner_driver = (
        "import sys; from pathlib import Path; "
        "from mcitlib.config.schema import Command; from mcitlib.runner import execute_commands; "
        f"cmd = Command(argv={[sys.executable, '-c', worker_script, str(hang_flag), str(ready_flag), '--output', str(output)]!r}, kind='eval'); "
        f"execute_commands([cmd], Path({str(run_dir)!r}), Path({str(tmp_path)!r}))"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", runner_driver],
        start_new_session=True,
    )
    deadline = time.monotonic() + 15
    while not ready_flag.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert ready_flag.exists()
    os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=10)
    assert output.read_text() == "partial"

    hang_flag.unlink()
    resumed = execute_commands(commands, run_dir, tmp_path, resume=True)
    assert [item["status"] for item in resumed] == ["completed"]
    assert output.read_text() == "complete"

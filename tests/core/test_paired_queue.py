# SPDX-License-Identifier: Apache-2.0
import multiprocessing
import os
import socket
from pathlib import Path
from types import SimpleNamespace

from mcitlib.validation.paired_queue import forward_decision, method_lock, save_state


def test_excluded_dgg_matches_only_the_registered_mainline(tmp_path, monkeypatch):
    host = socket.gethostname()
    queue = tmp_path / "logs/cl_vista/videollava/.paired-queue"
    policy = queue / "excluded-launchers" / host / "dgg"
    policy.parent.mkdir(parents=True)
    policy.write_text("/jobs/mainline.sh\n")
    args = SimpleNamespace(command="train", benchmark="cl_vista", backbone="videollava", method="dgg")
    proc = Path(f"/proc/{os.getppid()}/cmdline")
    def set_parent(argv):
        def read_cmdline(path):
            assert path == proc
            return b"\0".join(argv) + b"\0"
        monkeypatch.setattr(Path, "read_bytes", read_cmdline)

    set_parent([b"bash", b"/jobs/mainline.sh"])
    assert forward_decision(args, tmp_path) == os.EX_TEMPFAIL
    assert not (queue / "dgg.json").exists()
    args.dry_run = True
    assert forward_decision(args, tmp_path) is None
    args.dry_run = False
    set_parent([b"bash", b"/jobs/separate.sh"])
    assert forward_decision(args, tmp_path) is None


def _forward(root, messages):
    args = SimpleNamespace(command="train", benchmark="ucit", backbone="llava", method="dgg")
    messages.put("ready")
    messages.put(forward_decision(args, root))


def test_method_ownership_and_receipt(tmp_path):
    args = SimpleNamespace(command="doctor", benchmark="ucit", backbone="llava", method="dgg")
    assert forward_decision(args, tmp_path) is None
    queue = tmp_path / "logs/ucit/llava/.paired-queue"
    queue.mkdir(parents=True)
    (queue / ("forward-" + socket.gethostname())).touch()
    ctx = multiprocessing.get_context("spawn")
    messages = ctx.Queue()
    with method_lock(queue, "dgg"):
        save_state(queue / "dgg.json", {"owner": "reverse", "status": "started"})
        process = ctx.Process(target=_forward, args=(tmp_path, messages))
        process.start()
        assert messages.get(timeout=15) == "ready"
        with method_lock(queue, "dgg", blocking=False) as duplicate:
            assert duplicate is None
        save_state(queue / "dgg.json", {"owner": "reverse", "status": "pass"})
    assert messages.get(timeout=15) == 0
    process.join(15)
    assert process.exitcode == 0
    save_state(queue / "dgg.json", {"owner": "reverse", "status": "failed",
                                      "retry": {"gpus": "0,1", "ports": {"train": 29816}}})
    assert forward_decision(args, tmp_path) is None
    assert (args.gpus, args.master_port) == ("0,1", 29816)
    args.gpus = "0,1,2,3"
    assert forward_decision(args, tmp_path) is None
    assert args.gpus == "0,1"
    args.method = "modalprompt"
    assert forward_decision(args, tmp_path) is None
    assert (queue / "modalprompt.json").is_file()


def test_live_reverse_checkpointing_override_and_takeover(tmp_path, monkeypatch):
    queue = tmp_path / "logs/ucit/llava/.paired-queue"
    policy = queue / "no-gradient-checkpointing" / "reverse-host"
    policy.mkdir(parents=True)
    (policy / "modalprompt").touch()

    def invoke(host, method="modalprompt", **options):
        monkeypatch.setattr(socket, "gethostname", lambda: host)
        args = SimpleNamespace(command="train", benchmark="ucit", backbone="llava",
                               method=method, no_gradient_checkpointing=False, **options)
        assert forward_decision(args, tmp_path) is None
        return args.no_gradient_checkpointing

    assert invoke("reverse-host", dry_run=True)
    assert invoke("reverse-host")
    assert not invoke("other-host")
    assert not invoke("reverse-host", method="dgg")
    assert not invoke("reverse-host", task=1)
    assert not (queue / "modalprompt.json").exists()
    save_state(queue / "modalprompt.json", {"owner": "reverse", "host": "reverse-host",
               "status": "failed", "retry": {"gpus": "0,1", "ports": {"train": 29815}}})
    (queue / "forward-forward-host").touch()
    assert invoke("forward-host")
    assert invoke("forward-host")


def test_reserved_followup_waits_without_claiming_the_method(tmp_path, monkeypatch):
    from mcitlib.validation import paired_queue

    queue = tmp_path / "logs/ucit/llava/.paired-queue"
    previous = tmp_path / "logs/ucit/internvl/.paired-queue"
    queue.mkdir(parents=True)
    previous.mkdir(parents=True)
    (queue / ("forward-" + socket.gethostname())).touch()
    record = queue / "keeplora.json"
    save_state(record, {"owner": "reverse", "status": "reserved", "after_backbone": "internvl"})
    args = SimpleNamespace(command="doctor", benchmark="ucit", backbone="llava", method="keeplora")

    def finish_on_reserved_worker(_):
        with method_lock(queue, "keeplora", blocking=False) as lease:
            assert lease is not None
            save_state(record, {"owner": "reverse", "status": "pass"})

    monkeypatch.setattr(paired_queue.time, "sleep", finish_on_reserved_worker)
    assert forward_decision(args, tmp_path) == 0


def test_registered_dcl_legacy_launcher_keeps_expert_and_router_resume_ports(tmp_path, monkeypatch):
    monkeypatch.delenv("MCITLIB_MRLORA_EXPERT_FIRST", raising=False)
    policy = tmp_path / "logs/mllm_dcl/llava/.paired-queue/mrlora-router-first"
    policy.mkdir(parents=True)
    ports = {"train": 29812, "router": 29862}
    save_state(policy / socket.gethostname(), ports)

    def resolve(command, sequence, port, **options):
        args = SimpleNamespace(command=command, sequence=sequence, master_port=port,
                               benchmark="mllm_dcl", backbone="llava", method="mrlora",
                               validation_fixes=True, **options)
        assert forward_decision(args, tmp_path) is None
        return args.sequence, args.master_port

    for command in ("doctor", "train"):
        assert resolve(command, "router", 29862) == ("train", 29812)
        assert resolve(command, "train", 29812) == ("router", 29862)
    assert resolve("train", "router", 30000) == ("router", 30000)
    assert resolve("train", "router", 29862, task=1) == ("router", 29862)
    monkeypatch.setenv("MCITLIB_MRLORA_EXPERT_FIRST", "1")
    assert resolve("train", "router", 29862) == ("router", 29862)

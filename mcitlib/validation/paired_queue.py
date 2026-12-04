# SPDX-License-Identifier: Apache-2.0
"""Coordinate a registered forward CLI worker with a reverse method-level worker."""
import json
import os
import socket
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def save_state(path, state):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".state.")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


@contextmanager
def method_lock(queue, method, *, blocking=True):
    import fcntl

    with (queue / (method + ".lock")).open("a") as lock:
        flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
        try:
            fcntl.flock(lock, flags)
        except BlockingIOError:
            yield None
            return
        yield lock


def forward_decision(args, project):
    """Apply registered whole-method settings and coordinate the forward worker."""
    if (args.command not in ("doctor", "train", "metrics")
            or getattr(args, "task", None) is not None or getattr(args, "run_dir", None)):
        return None
    fields = [getattr(args, key, None) for key in ("benchmark", "backbone", "method")]
    if not all(isinstance(value, str) and value.isidentifier() for value in fields):
        return None
    benchmark, backbone, method = fields
    queue = project / "logs" / benchmark / backbone / ".paired-queue"
    host = socket.gethostname()
    # An already-running Bash loop retains its original method list. Match its
    # registered launcher before taking ownership or constructing a DGG plan.
    if method == "dgg" and args.command in ("doctor", "train") and not getattr(args, "dry_run", False):
        exclusion = queue / "excluded-launchers" / host / method
        if exclusion.is_file():
            launcher = os.fsencode(exclusion.read_text().strip())
            parent = Path(f"/proc/{os.getppid()}/cmdline").read_bytes().split(b"\0")
            if launcher and launcher in parent and Path(os.fsdecode(parent[0])).name == "bash":
                print(f"[paired queue] DEFERRED {backbone}/{benchmark}/{method}: separate run", flush=True)
                return os.EX_TEMPFAIL
    checkpointing_overrides = queue / "no-gradient-checkpointing"
    training = args.command in ("doctor", "train")
    # Already-loaded DCL launchers request the router before the experts. Their CLI
    # children retain the canonical port for each sequence so retries use its markers.
    if (training and method == "mrlora" and benchmark == "mllm_dcl"
            and getattr(args, "validation_fixes", False) and not getattr(args, "dry_run", False)
            and os.environ.get("MCITLIB_MRLORA_EXPERT_FIRST") != "1"):
        legacy = queue / "mrlora-router-first" / host
        if legacy.is_file():
            ports = json.loads(legacy.read_text())
            if args.master_port == ports[args.sequence]:
                args.sequence = "train" if args.sequence == "router" else "router"
                args.master_port = ports[args.sequence]
                print(f"[paired queue] MR-LoRA effective sequence={args.sequence} port={args.master_port}",
                      file=sys.stderr, flush=True)
    if training and (checkpointing_overrides / host / method).is_file():
        args.no_gradient_checkpointing = True
    if getattr(args, "dry_run", False) or not (queue / ("forward-" + host)).is_file():
        return None
    record = queue / (method + ".json")
    if record.exists():
        prior = json.loads(record.read_text())
        if prior.get("status") == "reserved" and prior.get("owner") == "reverse":
            # Another backbone on the same allocation must finish this method first.
            # Leave our own lock free for the incoming worker.
            predecessor = prior["after_backbone"]
            if not predecessor.isidentifier() or predecessor == backbone:
                raise ValueError(f"Invalid predecessor backbone: {predecessor}")
            other_queue = project / "logs" / benchmark / predecessor / ".paired-queue"
            with method_lock(other_queue, method):
                pass
            # Allow the successor to start its Python process after the parent unlocks.
            deadline = time.monotonic() + 120
            while json.loads(record.read_text()).get("status") == "reserved":
                if time.monotonic() >= deadline:
                    print(f"[paired queue] reserved worker did not start {backbone}/{method}", flush=True)
                    return 1
                time.sleep(1)
    with method_lock(queue, method):
        if not record.exists():
            save_state(record, {"owner": "forward"})
            return None
        state = json.loads(record.read_text())
        if state["owner"] == "reverse":
            print(f"[paired queue] {backbone}/{method}: reverse worker {state['status']}", flush=True)
            if state["status"] == "reserved":
                # A new reservation arrived between the initial read and the lock.
                return 1
            if state["status"] == "pass":
                return 0
            # Acquiring the lease means the reverse process has finished or exited.
            # Continue its exact command layout so --resume can use completed steps.
            retry = state["retry"]
            reverse_host = state.get("host")
            if reverse_host and (checkpointing_overrides / reverse_host / method).is_file():
                retry["no_gradient_checkpointing"] = True
            state = {"owner": "forward", "retry": retry}
            save_state(record, state)
        if "retry" in state and training:
            args.gpus = state["retry"]["gpus"]
            args.master_port = state["retry"]["ports"][getattr(args, "sequence", "train")]
            if state["retry"].get("no_gradient_checkpointing"):
                args.no_gradient_checkpointing = True
        return None

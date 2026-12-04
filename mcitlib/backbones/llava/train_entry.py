# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Deepspeed entry point preserving v3's two training paths.

Run through the deepspeed launcher as ``deepspeed ... --module mcitlib.backbones.llava.train_entry``.
Setting ``MCITLIB_SELFCHECK=1`` imports everything the real run needs (without applying the
flash-attention patch, building a model, or training) and exits; ``mcitlib doctor`` uses it.
"""
from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

from ...gpus import effective_gradient_checkpointing


def apply_task_batch_override(argv: list[str]) -> None:
    """Apply this worker's task-specific settings before Trainer and DeepSpeed parse argv."""
    if "--logging_dir" not in argv or "--output_dir" not in argv:
        return
    log_dir = Path(argv[argv.index("--logging_dir") + 1])
    run_state = log_dir.parent.parent
    if log_dir.parent.name != "logs" or run_state.name != ".mcitlib":
        return
    output = Path(argv[argv.index("--output_dir") + 1])
    profile = run_state / "batch-overrides" / socket.gethostname() / (output.name + ".json")
    try:
        settings = json.loads(profile.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if settings["output_dir"] != str(output) or settings["world_size"] != world_size:
        raise ValueError(f"Batch override does not match checkpoint or world size: {profile}")
    batch = settings["per_device_train_batch_size"]
    accum = settings["gradient_accumulation_steps"]
    checkpointing = settings["gradient_checkpointing"]
    if type(batch) is not int or batch < 1 or type(accum) is not int or accum < 1 or type(checkpointing) is not bool:
        raise ValueError(f"Invalid training batch settings in {profile}")
    checkpointing = effective_gradient_checkpointing(os.environ.get("MCITLIB_METHOD"), checkpointing)
    settings["gradient_checkpointing"] = checkpointing
    batch_index = argv.index("--per_device_train_batch_size") + 1
    accum_index = argv.index("--gradient_accumulation_steps") + 1
    checkpoint_index = argv.index("--gradient_checkpointing") + 1
    if batch * accum != int(argv[batch_index]) * int(argv[accum_index]):
        raise ValueError(f"Batch override would change the effective batch size: {profile}")
    argv[batch_index] = str(batch)
    argv[accum_index] = str(accum)
    argv[checkpoint_index] = str(checkpointing)
    print(f"Applied task batch override {profile}: {json.dumps(settings, sort_keys=True)}", flush=True)


def main() -> None:
    if os.environ.get('MCITLIB_METHOD') == 'same' and os.environ.get('MCITLIB_BACKBONE', 'llava') not in {'llava', 'internvl'}:
        raise ValueError('SAME prior integration supports only the LLaVA and InternVL backbones')
    from .overrides import import_llava, install_model_override

    import_llava()
    if os.environ.get("MCITLIB_BACKBONE") == "internvl":
        from ..internvl.overrides import install_vision_factory

        install_vision_factory()
    selfcheck = os.environ.get("MCITLIB_SELFCHECK") == "1"
    from llava.train.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn

    if not selfcheck:
        replace_llama_attn_with_flash_attn()
    install_model_override(os.environ.get("MCITLIB_MODEL_OVERRIDE"))
    entry = os.environ.get("MCITLIB_TRAIN_ENTRY", "standard")
    if entry == "standard":
        from .standard_train import train
    elif entry == "moe":
        # Install type mappings and save/load compatibility before the
        # training module binds any peft helpers in this fresh rank process.
        from ...tuners._peft_registry import install_method_adapter

        install_method_adapter(os.environ.get("MCITLIB_METHOD", "moelora"))
        from .moe_train import train
    else:
        raise ValueError(f"unknown MCITLIB_TRAIN_ENTRY: {entry}")
    if selfcheck:
        if os.environ.get("MCITLIB_METHOD") == "pclr":
            from ...methods._pclr import llava  # noqa: F401
        if os.environ.get("MCITLIB_METHOD") == "dgg":
            from ...methods._dgg import runtime  # noqa: F401
        if os.environ.get("MCITLIB_METHOD") == "same":
            from ...methods._same import prior  # noqa: F401
        print(json.dumps({"selfcheck": "ok", "entry": entry, "method": os.environ.get("MCITLIB_METHOD")}))
        return
    if entry == "moe":
        apply_task_batch_override(sys.argv)
    train()


if __name__ == "__main__":
    main()

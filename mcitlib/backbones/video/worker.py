# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Native video worker launched with the selected backbone's Python and PEFT."""
import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path


def report(values):
    print(json.dumps(values, default=str), flush=True)


def media_file(root, stem, extensions):
    base = Path(root) / stem
    if base.is_file():
        return base
    return next(p for ext in extensions if (p := Path(str(base) + ext)).is_file())


def native_train_module(backbone):
    name = "videollava.train.train" if backbone == "videollava" else "videollama2.train"
    return importlib.import_module(name)


def doctor(args):
    import deepspeed
    import peft
    import torch
    import transformers
    from decord import VideoReader, cpu
    from transformers import AutoTokenizer

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    module = native_train_module(args.backbone)
    native = Path(os.environ["PYTHONPATH"]).resolve()
    if native not in Path(module.__file__).resolve().parents:
        raise RuntimeError(f"Native training package escaped its runtime: {module.__file__}")
    if Path(sys.prefix) not in Path(peft.__file__).resolve().parents:
        raise RuntimeError(f"Native PEFT escaped the selected environment: {peft.__file__}")
    config = json.loads((Path(args.base) / "config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.base, use_fast=False, local_files_only=True)
    raw = VideoReader(args.video, ctx=cpu(0), num_threads=1)
    indices = [i * (len(raw) - 1) // 7 for i in range(8)]
    if args.backbone == "videollava":
        from videollava.model.multimodal_encoder.languagebind import (
            LanguageBindVideoConfig,
            LanguageBindVideoProcessor,
        )
        importlib.import_module("videollava.train.llama_flash_attn_monkey_patch")

        tower = LanguageBindVideoConfig.from_pretrained(config["mm_video_tower"], local_files_only=True)
        processor = LanguageBindVideoProcessor(tower)
        pixels = processor(args.video, return_tensors="pt")["pixel_values"][0]
        if pixels.ndim != 4 or tuple(pixels.shape[:2]) != (3, 8):
            raise ValueError(f"Expected LanguageBind [C,T,H,W], got {pixels.shape}")
    else:
        from transformers import CLIPImageProcessor
        from videollama2.mm_utils import frame_sample, process_video

        indices = frame_sample(len(raw), mode="uniform", num_frames=8).tolist()
        processor = CLIPImageProcessor.from_pretrained(config["mm_vision_tower"], local_files_only=True)
        pixels = process_video(args.video, processor, aspect_ratio="pad", num_frames=8)
        if pixels.ndim != 4 or tuple(pixels.shape[:2]) != (8, 3):
            raise ValueError(f"Expected VideoLLaMA2 [T,C,H,W], got {pixels.shape}")
    if len(set(indices)) < 2 or tensor_frame_difference(pixels, args.backbone) == 0:
        raise ValueError("The video probe lacks temporal variation")
    if args.backbone == "videollava":
        from deepspeed.ops.op_builder import CPUAdamBuilder

        optimizer = CPUAdamBuilder().load()
        report({"event": "cpu_adam_ready", "extension": optimizer.__file__,
                "cc": os.environ.get("CC"), "cxx": os.environ.get("CXX")})
    report({
        "event": "doctor", "argv": sys.argv, "python": sys.executable,
        "native_train": module.__file__, "pythonpath": os.environ["PYTHONPATH"],
        "peft": peft.__file__, "peft_version": peft.__version__, "transformers": transformers.__version__,
        "deepspeed": deepspeed.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
        "physical_visibility": os.environ.get("CUDA_VISIBLE_DEVICES"), "logical_device": torch.cuda.current_device(),
        "gpu": torch.cuda.get_device_name(), "rank": os.environ.get("LOCAL_RANK"),
        "tokens": len(tokenizer), "native_sampled_indices": indices, "input_tensor": list(pixels.shape),
        "processor": type(processor).__name__, "projector": config["mm_projector_type"],
    })


def tensor_frame_difference(pixels, backbone):
    frames = pixels.transpose(0, 1) if backbone == "videollava" else pixels
    return float((frames - frames[0]).abs().max())


def install_training_hooks(module, backbone, method_hooks=None, observe=False):
    # The native trainer still owns its optimizer, loss forward and lifecycle.
    from contextlib import nullcontext

    import torch
    from transformers import TrainerCallback

    def is_adapter(name):
        return ".lora_" in name

    def is_projector(name):
        return ".mm_projector." in name

    def freeze_sample(param):
        return param.detach().reshape(-1)[::max(1, param.numel() // 64)].cpu().clone()

    def train_snapshot(model):
        return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}

    class Observe(TrainerCallback):
        def on_train_begin(self, args, state, control, model, **kwargs):
            self.before = train_snapshot(model)
            target_names = [n for n in self.before if is_adapter(n)]
            self.frozen, self.method_state = {}, {}
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    continue
                if getattr(method_hooks, "method", None) == "same" and ".lora_state." in name:
                    self.method_state[name] = freeze_sample(parameter)
                else:
                    self.frozen[name] = freeze_sample(parameter)
            freeze_projector = bool(getattr(args, "freeze_mm_mlp_adapter", False))
            has_projector = any(is_projector(n) for n in self.before)
            if not target_names or (freeze_projector and has_projector) or (
                not freeze_projector and not has_projector
            ) or any(
                "tower" in n or not (is_adapter(n) or (not freeze_projector and is_projector(n))) for n in self.before
            ):
                raise RuntimeError(f"Unexpected trainable targets: {list(self.before)}")
            target_layers = {n.rsplit(".lora_", 1)[0] for n in target_names}
            expected_targets = 32 * (3 if getattr(method_hooks, "method", None) == "same" else 7)
            if len(target_layers) != expected_targets:
                raise RuntimeError(f"LoRA targets do not match the expected {expected_targets} language linears")
            media_shapes = []
            core = model.get_model()
            tower = core.get_video_tower() if backbone == "videollava" else core.get_vision_tower()

            def observe_media(_tower, inputs, output):
                if media_shapes:
                    return
                media_shapes.append(tuple(inputs[0].shape))
                report({"event": "vision_forward", "shape": media_shapes[0],
                        "features": tuple(output.shape), "dtype": str(inputs[0].dtype),
                        "feature_dtype": str(output.dtype), "tower_class": type(_tower).__name__})

            self.hook = tower.register_forward_hook(observe_media)
            self.media_shapes = media_shapes
            report({
                "event": "training_start", "previous": _option("--previous_task_model_path"),
                "dtype": str(next(model.parameters()).dtype), "trainable": len(self.before),
                "lora_targets": len(target_layers), "sampled_frozen_tensors": len(self.frozen),
                "projector_class": type(core.mm_projector).__name__, "gpu": torch.cuda.get_device_name(),
                "logical_device": torch.cuda.current_device(), "world_size": args.world_size, "argv": sys.argv,
            })

        def on_train_end(self, args, state, control, model, **kwargs):
            self.hook.remove()
            after = train_snapshot(model)
            changed = [n for n, previous in self.before.items() if not torch.equal(previous, after[n])]
            drift = [n for n, p in model.named_parameters() if n in self.frozen and (
                p.requires_grad or not torch.equal(self.frozen[n], freeze_sample(p))
            )]
            if drift:
                raise RuntimeError(f"Sampled frozen parameters changed: {drift[:8]}")
            changed_state = sum(not torch.equal(self.method_state[n], freeze_sample(p))
                                for n, p in model.named_parameters() if n in self.method_state)
            if self.method_state and not changed_state:
                raise RuntimeError("SAME did not update its non-gradient spectral or routing state")
            loss = [entry["loss"] for entry in state.log_history if "loss" in entry]
            if not self.media_shapes or not loss or not all(0 < value < float("inf") for value in loss):
                raise RuntimeError(f"No valid real video update: loss={loss} media={self.media_shapes}")
            freeze_projector = bool(getattr(args, "freeze_mm_mlp_adapter", False))
            projector_changed = any(is_projector(n) for n in changed)
            if not any(is_adapter(n) for n in changed) or (
                freeze_projector and projector_changed
            ) or (not freeze_projector and not projector_changed):
                raise RuntimeError(f"Missing LoRA/projector update: {len(changed)} changed tensors")
            router_updates = sum(".lora_router." in n for n in changed)
            if method_hooks is not None and method_hooks.method in {"moelora", "clmoe"} and not router_updates:
                raise RuntimeError("The trainable expert router did not update")
            report({"event": "parameters_updated", "router_tensors_changed": router_updates, "step": state.global_step, "loss": loss,
                    "lora_tensors_changed": sum(map(is_adapter, changed)),
                    "projector_tensors_changed": sum(map(is_projector, changed)),
                    "method_state_tensors_changed": changed_state,
                    "sampled_frozen_tensors_equal": len(self.frozen),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved()})

    trainer = "LLaVATrainer" if backbone == "videollava" else "VideoLLaMA2Trainer"
    original = getattr(module, trainer)

    class ObservedTrainer(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if observe:
                self.add_callback(Observe())

        def create_optimizer(self):
            optimizer = super().create_optimizer()
            if getattr(method_hooks, "method", None) == "dgg":
                self.optimizer = method_hooks.prepare_optimizer(self, optimizer)
                return self.optimizer
            return optimizer

        def compute_loss(self, model, inputs, return_outputs=False):
            if method_hooks is None:
                return super().compute_loss(model, inputs, return_outputs=return_outputs)
            loss, outputs = super().compute_loss(model, inputs, return_outputs=True)
            extra = method_hooks.loss(model, inputs, outputs, loss)
            if extra is not None:
                loss = loss + extra
                if not getattr(self, "_reported_video_extra", False) and extra.detach().abs().item() > 0:
                    report({"event": "auxiliary_loss", "method": method_hooks.method, "loss": extra.detach().item()})
                    self._reported_video_extra = True
            return (loss, outputs) if return_outputs else loss

        def train(self, *args, **kwargs):
            scope = method_hooks.checkpoint_scope(self.args) if method_hooks is not None else nullcontext(None)
            train_scope = getattr(method_hooks, "train_scope", None)
            lifecycle = train_scope(self) if train_scope is not None else nullcontext()
            if method_hooks is not None and method_hooks.method == "dgg":
                kwargs["resume_from_checkpoint"] = method_hooks.resume_checkpoint
            with scope as checkpoint, lifecycle:
                outcome = super().train(*args, **kwargs)
            if checkpoint is not None:
                report({"event": "non_reentrant_checkpoint", "calls": checkpoint.calls})
            return outcome

    setattr(module, trainer, ObservedTrainer)


def _option(flag):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else None


def method_bridge(method):
    # Select the environment's PEFT before MCITlib bootstraps its image vendor paths.
    import peft

    if Path(sys.prefix) not in Path(peft.__file__).resolve().parents:
        raise RuntimeError(f"Video worker imported PEFT outside the pinned environment: {peft.__file__}")
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from mcitlib.backbones.video import expert_hooks
    return expert_hooks


def train(args, remaining):
    import torch

    sys.argv = [sys.argv[0], *remaining]
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if args.backbone == "videollava":
        from videollava.train.llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
        replace_llama_attn_with_flash_attn()
    hooks = None
    if args.method_options:
        bridge = method_bridge(args.method)
        options = json.loads(args.method_options)
        if args.method in bridge.METHODS:
            hooks = bridge.ExpertHooks(
                args.method,
                options,
                previous_checkpoint=_option("--previous_task_model_path"),
                output_dir=_option("--output_dir"),
            )
        elif args.method == "same":
            from mcitlib.backbones.video.same import SameHooks

            hooks = SameHooks(args.backbone, options)
        elif args.method in {"disco", "hide"}:
            from mcitlib.backbones.video.video_priors import VideoPriorHooks

            if not bridge.install_method_adapter(args.method):
                raise RuntimeError(f"Missing route tuner for {args.method}")
            hooks = VideoPriorHooks(args.method, args.backbone, options)
        elif args.method == "pclr":
            from mcitlib.backbones.video.pclr import PCLRHooks

            hooks = PCLRHooks(args.backbone, options)
        elif args.method == "modalprompt":
            from mcitlib.backbones.video.modalprompt import ModalPromptHooks

            hooks = ModalPromptHooks(args.backbone, options)
        else:
            from mcitlib.backbones.video.auxiliary_hooks import (
                DGGHooks,
                KeepLoRAHooks,
                OctopusHooks,
                SEFEHooks,
            )

            hooks = {"dgg": DGGHooks, "keeplora": KeepLoRAHooks, "sefe": SEFEHooks, "octopus": OctopusHooks}[args.method](options)
    # Legacy native train modules bind PEFT's set_state_dict at import time.
    # Register and install their existing MCITlib state codec before that import.
    module = native_train_module(args.backbone)
    # A standalone DeepSpeed worker can start without the repository on sys.path.
    if __package__:
        from .supervision import require_original_sample
    else:
        from supervision import require_original_sample

    require_original_sample(module)
    if args.method not in {"pclr", "modalprompt"} and (args.observe or hooks is not None):
        install_training_hooks(module, args.backbone, hooks, args.observe)
    if args.backbone == "videollava":
        module.train(method_hooks=hooks)
    else:
        module.train("eager", method_hooks=hooks)
    if int(os.environ.get("RANK", 0)) == 0 and hasattr(hooks, "after_checkpoint"):
        hooks.after_checkpoint(_option("--output_dir"))


def _visible_gpu_ids() -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return [part.strip() for part in raw.split(",") if part.strip()]


def _shard_bounds(total: int, num_chunks: int, chunk_idx: int) -> tuple[int, int]:
    if num_chunks < 1:
        raise ValueError(f"--num-chunks must be >= 1, got {num_chunks}")
    if not (0 <= chunk_idx < num_chunks):
        raise ValueError(f"--chunk-idx must be in [0, {num_chunks}), got {chunk_idx}")
    base, rem = divmod(total, num_chunks)
    start = chunk_idx * base + min(chunk_idx, rem)
    end = start + base + (1 if chunk_idx < rem else 0)
    return start, end


def _build_shard_command(args, shard_output: Path, num_chunks: int, chunk_idx: int) -> list[str]:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--backbone", args.backbone, "--method", args.method]
    if getattr(args, "method_options", None):
        cmd.extend(["--method-options", args.method_options])
    if getattr(args, "worker_seed", None) is not None:
        cmd.extend(["--worker-seed", str(args.worker_seed)])
    cmd.append("generate")
    if getattr(args, "router", False):
        cmd.append("--router")
    if getattr(args, "merged", False):
        cmd.append("--merged")
    if hasattr(args, "max_new_tokens"):
        cmd.extend(["--max-new-tokens", str(args.max_new_tokens)])
    cmd.extend([
        "--base", str(args.base),
        "--checkpoint", str(args.checkpoint),
        "--media", str(args.media),
        "--questions", str(args.questions),
        "--answers", str(args.answers),
        "--predictions", str(shard_output),
        "--num-chunks", str(num_chunks),
        "--chunk-idx", str(chunk_idx),
        "--log-every", str(getattr(args, "log_every", 50)),
    ])
    return cmd


def _stop_processes(procs) -> None:
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    for proc in procs:
        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                proc.wait()


def _cleanup_paths(paths) -> None:
    for path in paths:
        try:
            Path(path).unlink()
        except FileNotFoundError:
            pass


def _run_sharded_generate(args, questions, question_keys, gpu_ids: list[str], *, popen_factory=subprocess.Popen) -> None:
    n_shards = min(len(gpu_ids), len(questions))
    output = Path(args.predictions)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.jsonl")
    if partial.exists():
        raise FileExistsError(f"Partial predictions already exist: {partial}")
    shard_paths = [output.with_name(f"{output.stem}.chunk{idx}of{n_shards}.jsonl") for idx in range(n_shards)]
    shard_partials = [p.with_suffix(".partial.jsonl") for p in shard_paths]
    _cleanup_paths([*shard_paths, *shard_partials])

    started = time.monotonic()
    report({
        "event": "generation_sharded_start",
        "backbone": args.backbone,
        "method": args.method,
        "total": len(questions),
        "num_chunks": n_shards,
        "gpus": gpu_ids[:n_shards],
        "predictions": str(output),
    })

    procs = []
    completed = False
    try:
        for idx in range(n_shards):
            cmd = _build_shard_command(args, shard_paths[idx], n_shards, idx)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_ids[idx]}
            procs.append(popen_factory(cmd, env=env))
        exit_codes = []
        for idx, proc in enumerate(procs):
            rc = proc.wait()
            exit_codes.append(rc)
            if rc != 0:
                _stop_processes(procs)
                raise RuntimeError(f"Inference shard {idx}/{n_shards} failed with exit code {rc}")
        expected_ids = [k[1] for k in question_keys]
        merged_count = 0
        try:
            with partial.open("x", encoding="utf-8") as out_handle:
                for shard_path in shard_paths:
                    with shard_path.open("r", encoding="utf-8") as in_handle:
                        for line in in_handle:
                            row = json.loads(line)
                            if (merged_count >= len(expected_ids)
                                    or type(row["question_id"]) is not type(expected_ids[merged_count])
                                    or row["question_id"] != expected_ids[merged_count]):
                                raise RuntimeError(f"Sharded prediction order/ID mismatch at row {merged_count}")
                            out_handle.write(line if line.endswith("\n") else line + "\n")
                            merged_count += 1
            if merged_count != len(expected_ids):
                raise RuntimeError(f"Sharded prediction count mismatch: got {merged_count}, expected {len(expected_ids)}")
            partial.rename(output)
        except Exception:
            _cleanup_paths([partial])
            raise
        completed = True
    finally:
        if not completed:
            _stop_processes(procs)
        _cleanup_paths([*shard_paths, *shard_partials])

    report({
        "event": "generation_complete",
        "count": len(questions),
        "num_chunks": n_shards,
        "elapsed_s": round(time.monotonic() - started, 2),
        "predictions": str(output),
    })


@contextmanager
def router_context(model, generation_length):
    """Measure the real visual expansion before the first attention operation."""
    config = model.config
    limit = int(config.max_position_embeddings)
    if not 0 < generation_length < limit:
        raise ValueError("Invalid router generation budget")
    name = "prepare_inputs_labels_for_multimodal"
    prepare = getattr(model, name)
    overridden = name in vars(model)
    length_key = "tokenizer_model_max_length"
    original = vars(config).get(length_key)
    configured = length_key in vars(config)

    def checked(*args, **kwargs):
        result = prepare(*args, **kwargs)
        embeddings = result[4]
        if embeddings is not None and embeddings.shape[-2] + generation_length > limit:
            raise ValueError(f"Expanded router prompt exceeds {limit} positions with generation budget")
        return result

    setattr(model, name, checked)
    try:
        setattr(config, length_key, None)
        yield
    finally:
        if configured:
            setattr(config, length_key, original)
        else:
            delattr(config, length_key)
        if overridden:
            setattr(model, name, prepare)
        else:
            delattr(model, name)


def check_router_logits(input_ids, scores):
    import torch

    # Negative infinity is valid for masked tokens. Every row needs a finite maximum.
    if not torch.isfinite(scores.amax(dim=-1)).all():
        raise FloatingPointError("Invalid router logits before greedy decoding")
    return scores


def ensure_videollava_router_dtype(model):
    """Promote Video-LLaVA router inference from fp16 to bf16 on supported GPUs.

    Video-LLaVA routers are trained in bfloat16, while upstream load_pretrained_model
    hardcodes float16. Long router prompts can overflow float16 activations and yield
    NaN/Inf logits before greedy decoding.
    """
    import torch

    if not hasattr(model, "to"):
        return model
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not cuda.is_available() or not getattr(cuda, "is_bf16_supported", lambda: False)():
        return model
    target = torch.bfloat16
    if getattr(model, "dtype", None) != target:
        model = model.to(dtype=target)
    for getter_name in ("get_video_tower", "get_image_tower"):
        getter = getattr(model, getter_name, None)
        if callable(getter):
            tower = getter()
            if tower is not None and hasattr(tower, "to") and getattr(tower, "dtype", None) != target:
                tower.to(dtype=target)
    return model


def videollava_router_output(model, video_processor, tokenizer, video, question, *, device="cuda:0", max_new_tokens=16):
    """Deterministic greedy router decoding for Video-LLaVA (avoids fp16 multinomial NaN/Inf)."""
    import torch
    from videollava.constants import (
        DEFAULT_IMAGE_TOKEN,
        DEFAULT_VID_END_TOKEN,
        DEFAULT_VID_START_TOKEN,
        IMAGE_TOKEN_INDEX,
    )
    from videollava.conversation import SeparatorStyle, conv_templates
    from videollava.eval.run_inference_video_qa_router import (
        ROUTER_PROMPT_PREFIX,
        ROUTER_PROMPT_SUFFIX,
    )
    from videollava.mm_utils import KeywordsStoppingCriteria, tokenizer_image_token

    routing_qs = ROUTER_PROMPT_PREFIX + question + ROUTER_PROMPT_SUFFIX
    if getattr(model.config, "mm_use_im_start_end", False):
        qs = DEFAULT_VID_START_TOKEN + "".join([DEFAULT_IMAGE_TOKEN] * 8) + DEFAULT_VID_END_TOKEN + "\n" + routing_qs
    else:
        qs = "".join([DEFAULT_IMAGE_TOKEN] * 8) + "\n" + routing_qs

    conv = conv_templates["llava_v1"].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    video_tensor = video_processor.preprocess(video, return_tensors="pt")["pixel_values"][0]
    target_dtype = getattr(model, "dtype", None)
    if target_dtype is not None:
        video_tensor = video_tensor.to(device=device, dtype=target_dtype)
    else:
        video_tensor = video_tensor.half().to(device)
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)

    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

    with torch.inference_mode(), router_context(model, int(max_new_tokens)):
        output_ids = model.generate(
            input_ids,
            images=[video_tensor],
            do_sample=False,
            max_new_tokens=int(max_new_tokens),
            use_cache=True,
            stopping_criteria=[stopping_criteria],
            logits_processor=[check_router_logits],
        )

    input_token_len = input_ids.shape[1]
    outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()
    if outputs.endswith(stop_str):
        outputs = outputs[:-len(stop_str)].strip()
    return outputs


def generate(args):
    num_chunks = getattr(args, "num_chunks", 1)
    chunk_idx = getattr(args, "chunk_idx", 0)
    log_every = getattr(args, "log_every", 50)
    if log_every < 1:
        raise ValueError(f"--log-every must be >= 1, got {log_every}")
    generation_options = {}
    if hasattr(args, "max_new_tokens"):
        if args.max_new_tokens < 1:
            raise ValueError(f"--max-new-tokens must be >= 1, got {args.max_new_tokens}")
        generation_options["max_new_tokens"] = args.max_new_tokens
    elif args.router:
        generation_options["max_new_tokens"] = 16
    questions = json.loads(Path(args.questions).read_text())
    answers = json.loads(Path(args.answers).read_text())
    answer_map = {(type(row["question_id"]), row["question_id"]): row["answer"] for row in answers}
    question_keys = [(type(row["question_id"]), row["question_id"]) for row in questions]
    if len(question_keys) != len(questions) or len(set(question_keys)) != len(question_keys) or set(question_keys) != answer_map.keys() or len(answers) != len(answer_map):
        raise ValueError("Question/answer IDs do not pair uniquely")
    checkpoint = Path(args.checkpoint)
    is_base = checkpoint.resolve() == Path(args.base).resolve()
    standalone = (args.method in {"pclr", "modalprompt"}) and not is_base
    if not is_base and not standalone and not args.merged and (not (checkpoint / "non_lora_trainables.bin").is_file() or not (checkpoint / "adapter_config.json").is_file()):
        raise FileNotFoundError(f"Missing LoRA or projector state in {checkpoint}")

    start, end = _shard_bounds(len(questions), num_chunks, chunk_idx)
    if num_chunks == 1:
        gpu_ids = _visible_gpu_ids()
        if len(gpu_ids) > 1 and len(questions) > 1:
            _run_sharded_generate(args, questions, question_keys, gpu_ids)
            return
    shard_questions = questions[start:end]
    shard_keys = question_keys[start:end]

    from contextlib import nullcontext

    import torch
    if not is_base and args.method in {"moelora", "clmoe", "olora", "smolora", "sigma", "disco", "hide", "same"}:
        bridge = method_bridge(args.method)
        if not bridge.install_method_adapter(args.method):
            raise RuntimeError(f"Missing expert tuner for {args.method}")
    llava = args.backbone == "videollava"
    options = json.loads(getattr(args, "method_options", None) or "{}")
    policy = {k: options[k] for k in ("router_protocol", "hide_fusion", "ins_type") if k in options}
    if llava and args.router:
        if policy.get("router_protocol", "expanded-greedy-v2") != "expanded-greedy-v2":
            raise ValueError("Unsupported router protocol")
        policy["router_protocol"] = "expanded-greedy-v2"
    if standalone:
        import importlib

        method_bridge(args.method)
        module = importlib.import_module(f"mcitlib.backbones.video.{args.method}")
        tokenizer, routed, routed_processor = module.load_for_inference(args.backbone, args.base, args.checkpoint)
    if llava:
        if not args.router:
            from videollava.eval.run_inference_video_qa import get_model_output
        from videollava.model.builder import load_pretrained_model

        if standalone:
            model, processor = routed, routed_processor
        else:
            tokenizer, model, processor, _ = load_pretrained_model(
                args.checkpoint, None if args.merged else args.base,
                "videollava" if args.merged else "videollava-lora", device_map={"": "cuda:0"},
                merge_adapter=args.method != "octopus",
            )
        if args.router:
            model = ensure_videollava_router_dtype(model)
        args.device = "cuda:0"
        extensions = (".mp4", ".avi", ".mov", ".mkv")
    else:
        from videollama2 import mm_infer, model_init
        from videollama2.utils import disable_torch_init

        if standalone:
            model, processor = routed, routed_processor
        else:
            disable_torch_init()
            model, processor, tokenizer = model_init(
                args.checkpoint, None if args.merged else args.base, device_map={"": "cuda:0"},
                merge_adapter=args.method != "octopus",
            )
        extensions = (".mp4", ".webm", ".avi", ".mov", ".mkv")
    model.eval()
    if not is_base and args.method == "smolora" and args.method_options:
        target_ins_type = policy.get("ins_type")
        if type(target_ins_type) is not int or not 0 <= target_ins_type < 8:
            raise ValueError("SMoLoRA requires the CL-VISTA evaluation domain index")
        from mcitlib.tuners.mcit_separable_expert_lora import MCITSeparableExpertLoraLinear

        updated = 0
        for module in model.modules():
            if isinstance(module, MCITSeparableExpertLoraLinear):
                module.ins_type = target_ins_type
                module._eval_fast_cache = None
                updated += 1
        if updated != 224:
            raise RuntimeError("SMoLoRA video inference expected separable expert LoRA layers")
        report({"event": "smolora_eval_ins_type", "ins_type": target_ins_type, "layers": updated})
    if not is_base and args.method == "octopus":
        method_bridge("octopus")
        from mcitlib.methods._octopus.runtime import attach_validated_history
        from mcitlib.methods._octopus.state import load_manifest

        history = load_manifest(checkpoint)
        if history:
            attach_validated_history(model, history)
        # Native video helpers pass input_ids positionally. The injected
        # LoRA and history layers are on the underlying native model.
        model = model.get_base_model()
        report({"event": "octopus_history_reloaded", "tasks": len(history)})
    if not is_base and args.method in {"disco", "hide"}:
        from mcitlib.backbones.video.video_priors import install_inference_prior

        install_inference_prior(model, tokenizer, args.backbone, args.method, checkpoint,
                                fusion=policy.get("hide_fusion", "legacy"))
    if not is_base and args.method == "same":
        from mcitlib.backbones.video.same import install_same_inference

        install_same_inference(model, tokenizer, args.backbone, checkpoint)
    chunk_label = f"{chunk_idx + 1}/{num_chunks}"
    report({
        "event": "reloaded_for_inference",
        "python": sys.executable,
        "checkpoint": str(checkpoint),
        "model_class": type(model).__name__,
        "dtype": str(model.dtype),
        "gpu": torch.cuda.get_device_name(),
        "chunk": chunk_label,
        "shard_start": start,
        "shard_end": end,
        "shard_size": len(shard_questions),
    })
    output = Path(args.predictions)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".partial.jsonl")
    infer_started = time.monotonic()
    with partial.open("x") as handle:
        for local_idx, (sample, qid) in enumerate(zip(shard_questions, shard_keys, strict=True), 1):
            video = str(media_file(args.media, sample["video_name"], extensions))
            question = sample["question"]
            if hasattr(model, "bind_question"):
                context = model.bind_question(question)
            elif hasattr(model, "bind_clip_video"):
                context = model.bind_clip_video(video)
            else:
                context = nullcontext()
            with context:
                if llava:
                    if args.router:
                        pred = videollava_router_output(
                            model, processor["video"], tokenizer, video, question,
                            device=args.device, max_new_tokens=generation_options.get("max_new_tokens", 16),
                        )
                    else:
                        pred = get_model_output(model, processor["video"], tokenizer, video, question, args)
                else:
                    clip = processor["video"](video)
                    if clip.ndim != 4 or clip.shape[0] != model.config.num_frames:
                        raise ValueError(f"Unexpected inference frame tensor: {clip.shape}")
                    if local_idx == 1:
                        report({"event": "eval_video", "chunk": chunk_label, "tensor_shape": list(clip.shape), "path": video})
                    prompt = question
                    if args.router:
                        from videollama2.eval.inference_video_qa_router import (
                            ROUTER_PROMPT_PREFIX,
                            ROUTER_PROMPT_SUFFIX,
                        )
                        prompt = ROUTER_PROMPT_PREFIX + question + ROUTER_PROMPT_SUFFIX
                    pred = mm_infer(clip, prompt, model=model, tokenizer=tokenizer, modal="video",
                                    do_sample=False, **generation_options)
            handle.write(json.dumps({**policy, "id": qid[1], "question_id": qid[1], "question": question,
                                     "answer": answer_map[qid], "pred": pred}, ensure_ascii=False) + "\n")
            handle.flush()
            if local_idx == 1 or local_idx % log_every == 0 or local_idx == len(shard_questions):
                elapsed = time.monotonic() - infer_started
                s_per_item = elapsed / local_idx
                report({
                    "event": "eval_progress",
                    "backbone": args.backbone,
                    "chunk": chunk_label,
                    "done": local_idx,
                    "total": len(shard_questions),
                    "global_total": len(questions),
                    "qid": qid[1],
                    "elapsed_s": round(elapsed, 1),
                    "s_per_item": round(s_per_item, 2),
                    "eta_s": round(s_per_item * (len(shard_questions) - local_idx), 1),
                })
    partial.rename(output)
    complete_event = {
        "event": "generation_complete",
        "count": len(shard_questions),
        "predictions": str(output),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    if num_chunks > 1:
        complete_event["chunk"] = chunk_label
    report(complete_event)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, choices=("videollava", "videollama2"))
    parser.add_argument("--method", default="lora_ft")
    parser.add_argument("--method-options")
    parser.add_argument("--worker-seed", type=int, help="Seed before native model initialization or sampling")
    sub = parser.add_subparsers(dest="stage", required=True)
    preflight = sub.add_parser("doctor")
    preflight.add_argument("--base", required=True)
    preflight.add_argument("--video", required=True)
    trainer = sub.add_parser("train")
    trainer.add_argument("--observe", action="store_true")
    infer = sub.add_parser("generate")
    infer.add_argument("--router", action="store_true")
    infer.add_argument("--merged", action="store_true")
    infer.add_argument("--num-chunks", type=int, default=1)
    infer.add_argument("--chunk-idx", type=int, default=0)
    infer.add_argument("--log-every", type=int, default=50)
    infer.add_argument("--max-new-tokens", type=int, default=argparse.SUPPRESS)
    for name in ("base", "checkpoint", "media", "questions", "answers", "predictions"):
        infer.add_argument(f"--{name}", required=True)
    replay = sub.add_parser("dgg_replay")
    replay.add_argument("--media", required=True)
    replay.add_argument("--output", required=True)
    replay.add_argument("--sources", required=True)
    args, remainder = parser.parse_known_args()
    if args.worker_seed is not None:
        from transformers import set_seed
        set_seed(args.worker_seed)
    if args.stage == "train":
        train(args, remainder)
    elif remainder and not all(part.startswith("--local_rank=") for part in remainder):
        parser.error(f"unrecognized arguments: {remainder}")
    elif args.stage == "doctor":
        doctor(args)
    elif args.stage == "dgg_replay":
        method_bridge("dgg")
        from mcitlib.backbones.video.auxiliary_hooks import prepare_dgg_replay

        report(prepare_dgg_replay(json.loads(args.sources), args.media, args.output))
    else:
        generate(args)


if __name__ == "__main__":
    main()

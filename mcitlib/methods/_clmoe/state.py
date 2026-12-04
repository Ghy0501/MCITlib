# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""CL-MoE Dual-Router (RMoE) statistics, task indexing, and Dynamic Momentum (MMoE) merging.

Implements the two core continual-learning components from CL-MoE (CVPR 2025,
``ECNU-ICALK/CL-MoE``):
1. Dual-Router MoE (RMoE): tracks per-task top-K expert selections, task-level
   average router weights ``G^T(t)``, and normalized layer-0 prompt anchors
   ``R_t`` during training; blends instance-level ``G^I(x)`` and nearest-anchor
   task-level ``G^T(t*)`` with balance ``beta`` (default 0.5) at inference.
2. Dynamic Momentum MoE (MMoE): partitions experts into task-specific
   (``E_t \\ E_pre``) vs task-shared/inactive, and updates expert LoRA weights
   ``theta_t = lambda * theta_{t-1} + (1 - lambda) * phi_t`` with ``gamma=0.7``
   (``1 - gamma = 0.3`` for task-specific experts, ``gamma = 0.7`` otherwise).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

CLMOE_STATE_FILENAME = "clmoe_state.json"
DEFAULT_TOP_K = 2
DEFAULT_GAMMA = 0.7
DEFAULT_BETA = 0.5

EXPERT_PARAM_RE = re.compile(r"\.lora[AB]\.(\d+)\.")
_ADAPTER_SCOPE_RE = re.compile(r"(\.lora_[AB])\.[^.]+\.(lora[AB]\.\d+\.)")


def canonical_adapter_key(name: str) -> str:
    """Normalize PEFT live parameter names and serialized adapter keys to a shared key."""
    key = name
    for prefix in ("base_model.model.", "base_model."):
        if key.startswith(prefix):
            key = key[len(prefix):]
    key = _ADAPTER_SCOPE_RE.sub(r"\1.\2", key)
    if key.endswith(".mlp.weight"):
        key = key[:-len(".mlp.weight")] + ".weight"
    return key


def expert_index_from_key(name: str) -> int | None:
    """Return the expert slot index from a ``loraA.{i}`` / ``loraB.{i}`` parameter name."""
    match = EXPERT_PARAM_RE.search(name)
    return int(match.group(1)) if match is not None else None


def load_adapter_state_dict(checkpoint_dir: str | Path) -> dict[str, torch.Tensor]:
    """Load ``adapter_model.bin`` or ``adapter_model.safetensors`` onto CPU."""
    directory = Path(checkpoint_dir)
    binary = directory / "adapter_model.bin"
    safe = directory / "adapter_model.safetensors"
    if binary.is_file():
        return torch.load(binary, map_location="cpu")
    if safe.is_file():
        from safetensors.torch import load_file

        return load_file(str(safe), device="cpu")
    raise FileNotFoundError(f"CL-MoE adapter weights not found in {directory}")


def _is_rank_zero() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    for env_key in ("RANK", "LOCAL_RANK"):
        raw = os.environ.get(env_key)
        if raw is not None and raw != "":
            try:
                return int(raw) in (0, -1)
            except ValueError:
                pass
    return True


def _distributed_device() -> torch.device:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        if torch.distributed.get_backend() == "nccl" and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


class CLMoETracker:
    """Zero-I/O in-memory accumulator for CL-MoE router stats and task anchors."""

    def __init__(
        self,
        *,
        task_id: int,
        expert_num: int,
        top_k: int = DEFAULT_TOP_K,
        gamma: float = DEFAULT_GAMMA,
        beta: float = DEFAULT_BETA,
    ) -> None:
        if expert_num < 1:
            raise ValueError(f"expert_num must be >= 1, got {expert_num}")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        self.task_id = int(task_id)
        self.expert_num = int(expert_num)
        self.top_k = max(1, min(int(top_k), self.expert_num))
        self.gamma = float(gamma)
        self.beta = float(beta)

        self.expert_counts: torch.Tensor | None = None
        self.tied_count: torch.Tensor | None = None
        self.router_weight_sum: torch.Tensor | None = None
        self.router_token_count: torch.Tensor | None = None
        self.anchor_sum: torch.Tensor | None = None
        self.anchor_count: torch.Tensor | None = None
        self._synced = False

    def reset(self) -> None:
        self.expert_counts = None
        self.tied_count = None
        self.router_weight_sum = None
        self.router_token_count = None
        self.anchor_sum = None
        self.anchor_count = None
        self._synced = False

    def record_router(self, router: torch.Tensor) -> None:
        """Accumulate top-K selection counts (excluding ties) and softmax weight sums."""
        with torch.no_grad():
            r_det = router.detach()
            device = r_det.device
            if self.expert_counts is None:
                self.expert_counts = torch.zeros(self.expert_num, dtype=torch.int64, device=device)
                self.tied_count = torch.zeros(1, dtype=torch.int64, device=device)
                self.router_weight_sum = torch.zeros(self.expert_num, dtype=torch.float64, device=device)
                self.router_token_count = torch.zeros(1, dtype=torch.int64, device=device)
            acc_dev = self.expert_counts.device

            flat = r_det.reshape(-1, r_det.shape[-1])
            self.router_weight_sum += flat.to(torch.float64).sum(dim=0).to(acc_dev)
            self.router_token_count += flat.shape[0]

            k = min(self.top_k, flat.shape[-1])
            values, indices = torch.topk(flat, k, dim=-1)
            if k >= 2:
                tied = values[:, 0] == values[:, 1]
                num_tied = tied.sum(dtype=torch.int64)
                self.tied_count += (num_tied * k).to(acc_dev)
                valid_idx = indices[~tied].reshape(-1)
            else:
                valid_idx = indices.reshape(-1)
            if valid_idx.numel() > 0:
                self.expert_counts += torch.bincount(valid_idx, minlength=self.expert_num).to(acc_dev)

    def record_anchor(self, hidden: torch.Tensor) -> None:
        """Accumulate normalized per-sample mean representations for task indexing (Eq. 7)."""
        with torch.no_grad():
            x = hidden.detach().to(torch.float32)
            if x.ndim == 3:
                pooled = x.mean(dim=1)
            elif x.ndim == 2:
                pooled = x
            else:
                return
            normalized = F.normalize(pooled, p=2, dim=-1)
            device = normalized.device
            if self.anchor_sum is None:
                self.anchor_sum = torch.zeros(normalized.shape[-1], dtype=torch.float64, device=device)
                self.anchor_count = torch.zeros(1, dtype=torch.int64, device=device)
            acc_dev = self.anchor_sum.device
            self.anchor_sum += normalized.to(torch.float64).sum(dim=0).to(acc_dev)
            self.anchor_count += normalized.shape[0]

    def sync_distributed(self) -> None:
        """All-reduce accumulated statistics across distributed ranks (idempotent)."""
        if self._synced:
            return
        self._synced = True
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return
        if torch.distributed.get_world_size() <= 1:
            return
        dist = torch.distributed
        dev = _distributed_device()
        if self.expert_counts is None:
            self.expert_counts = torch.zeros(self.expert_num, dtype=torch.int64, device=dev)
            self.tied_count = torch.zeros(1, dtype=torch.int64, device=dev)
            self.router_weight_sum = torch.zeros(self.expert_num, dtype=torch.float64, device=dev)
            self.router_token_count = torch.zeros(1, dtype=torch.int64, device=dev)
        else:
            self.expert_counts = self.expert_counts.to(dev)
            self.tied_count = self.tied_count.to(dev)
            self.router_weight_sum = self.router_weight_sum.to(dev)
            self.router_token_count = self.router_token_count.to(dev)

        dist.all_reduce(self.expert_counts, op=dist.ReduceOp.SUM)
        dist.all_reduce(self.tied_count, op=dist.ReduceOp.SUM)
        dist.all_reduce(self.router_weight_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(self.router_token_count, op=dist.ReduceOp.SUM)

        anchor_dim = torch.tensor(
            [0 if self.anchor_sum is None else int(self.anchor_sum.numel())],
            dtype=torch.int64,
            device=dev,
        )
        dist.all_reduce(anchor_dim, op=dist.ReduceOp.MAX)
        dim = int(anchor_dim.item())
        if dim > 0:
            if self.anchor_sum is None:
                self.anchor_sum = torch.zeros(dim, dtype=torch.float64, device=dev)
                self.anchor_count = torch.zeros(1, dtype=torch.int64, device=dev)
            else:
                self.anchor_sum = self.anchor_sum.to(dev)
                self.anchor_count = self.anchor_count.to(dev)
            dist.all_reduce(self.anchor_sum, op=dist.ReduceOp.SUM)
            dist.all_reduce(self.anchor_count, op=dist.ReduceOp.SUM)

    def summarize(self) -> dict[str, Any]:
        """Convert accumulated tensors into JSON-serializable task statistics."""
        if self.expert_counts is None or self.router_token_count is None:
            counts = [0] * self.expert_num
            tied = 0
            tokens = 0
            weights = [1.0 / self.expert_num] * self.expert_num
        else:
            counts = [int(v) for v in self.expert_counts.detach().cpu().tolist()]
            tied = int(self.tied_count.detach().cpu().item()) if self.tied_count is not None else 0
            tokens = int(self.router_token_count.detach().cpu().item())
            if tokens > 0 and self.router_weight_sum is not None:
                w = (self.router_weight_sum.detach().cpu() / float(tokens)).to(torch.float64)
                total = float(w.sum().item())
                weights = (w / total).tolist() if total > 0 else [1.0 / self.expert_num] * self.expert_num
            else:
                weights = [1.0 / self.expert_num] * self.expert_num

        ranked = sorted(
            range(self.expert_num),
            key=lambda idx: (-counts[idx], -weights[idx], idx),
        )
        top_experts = ranked[:self.top_k]

        anchor = None
        if self.anchor_sum is not None and self.anchor_count is not None:
            n_samples = int(self.anchor_count.detach().cpu().item())
            if n_samples > 0:
                mean_vec = (self.anchor_sum.detach().cpu() / float(n_samples)).to(torch.float32)
                norm = float(mean_vec.norm(p=2).item())
                if norm > 0:
                    anchor = (mean_vec / norm).tolist()

        return {
            "task_id": self.task_id,
            "expert_num": self.expert_num,
            "top_k": self.top_k,
            "expert_counts": counts,
            "tied_count": tied,
            "router_tokens": tokens,
            "top_experts": top_experts,
            "router_weights": [float(v) for v in weights],
            "anchor": anchor,
        }


def compute_momentum_weights(
    expert_num: int,
    current_experts: Sequence[int],
    history_experts: Sequence[int],
    *,
    gamma: float = DEFAULT_GAMMA,
) -> list[float]:
    """Compute per-expert MMoE momentum coefficients ``lambda_i`` (Paper Eq. 10).

    ``theta_t = lambda_i * theta_{t-1} + (1 - lambda_i) * phi_t``:
    - Task-specific experts (``i in E_t \\ E_pre``): ``lambda_i = 1 - gamma``
      (primarily retain current task weights ``phi_t``).
    - Task-shared (``i in E_t & E_pre``) or inactive/old (``i not in E_t``):
      ``lambda_i = gamma`` (primarily retain previous weights ``theta_{t-1}``).
    """
    if expert_num < 1:
        raise ValueError(f"expert_num must be >= 1, got {expert_num}")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    current_set = {int(i) for i in current_experts}
    history_set = {int(i) for i in history_experts}
    specific = current_set - history_set
    return [float(1.0 - gamma) if idx in specific else float(gamma) for idx in range(expert_num)]


def momentum_merge_state_dict(
    prev_state: Mapping[str, torch.Tensor],
    curr_state: Mapping[str, torch.Tensor],
    momentum_weights: Sequence[float],
) -> tuple[dict[str, torch.Tensor], int]:
    """Merge previous and current adapter state dicts via MMoE (Paper Eq. 12)."""
    prev_canonical = {canonical_adapter_key(k): v for k, v in prev_state.items()}
    merged: dict[str, torch.Tensor] = {}
    updated = 0
    for key, curr_tensor in curr_state.items():
        expert_idx = expert_index_from_key(key)
        if expert_idx is None or not (0 <= expert_idx < len(momentum_weights)):
            merged[key] = curr_tensor.clone()
            continue
        prev_tensor = prev_state.get(key)
        if prev_tensor is None:
            prev_tensor = prev_canonical.get(canonical_adapter_key(key))
        if prev_tensor is None or prev_tensor.shape != curr_tensor.shape:
            merged[key] = curr_tensor.clone()
            continue
        lam = float(momentum_weights[expert_idx])
        blended = (lam * prev_tensor.to(dtype=torch.float32, device="cpu")
                   + (1.0 - lam) * curr_tensor.to(dtype=torch.float32, device="cpu"))
        merged[key] = blended.to(dtype=curr_tensor.dtype)
        updated += 1
    return merged, updated


def apply_momentum_to_model(
    model: Any,
    prev_state: Mapping[str, torch.Tensor],
    momentum_weights: Sequence[float],
) -> int:
    """Apply MMoE momentum update in-place to ``loraA.{i}``/``loraB.{i}`` parameters."""
    prev_canonical = {canonical_adapter_key(k): v for k, v in prev_state.items()}
    updated = 0
    for name, param in model.named_parameters():
        expert_idx = expert_index_from_key(name)
        if expert_idx is None or not (0 <= expert_idx < len(momentum_weights)):
            continue
        prev_tensor = prev_state.get(name)
        if prev_tensor is None:
            prev_tensor = prev_canonical.get(canonical_adapter_key(name))
        if prev_tensor is None:
            continue
        lam = float(momentum_weights[expert_idx])
        if hasattr(param, "ds_id"):
            import deepspeed

            did_update = False
            with deepspeed.zero.GatheredParameters([param], modifier_rank=0):
                if _is_rank_zero() and prev_tensor.shape == param.data.shape:
                    with torch.no_grad():
                        prev_dev = prev_tensor.to(device=param.data.device, dtype=torch.float32)
                        blended = lam * prev_dev + (1.0 - lam) * param.data.to(torch.float32)
                        param.data.copy_(blended.to(dtype=param.data.dtype))
                    did_update = True
            if did_update or not _is_rank_zero():
                updated += 1
        else:
            if prev_tensor.shape != param.data.shape:
                continue
            with torch.no_grad():
                prev_dev = prev_tensor.to(device=param.data.device, dtype=torch.float32)
                blended = lam * prev_dev + (1.0 - lam) * param.data.to(torch.float32)
                param.data.copy_(blended.to(dtype=param.data.dtype))
            updated += 1
    return updated


def load_clmoe_state(checkpoint_dir: str | Path | None) -> dict[str, Any] | None:
    """Load persisted ``clmoe_state.json`` (or fallback legacy ``index_*.txt``)."""
    if checkpoint_dir is None:
        return None
    directory = Path(checkpoint_dir)
    if not directory.is_dir():
        return None
    state_path = directory / CLMOE_STATE_FILENAME
    if state_path.is_file():
        return json.loads(state_path.read_text(encoding="utf-8"))
    index_files = sorted(directory.glob("index_*.txt"))
    if not index_files:
        return None
    history: list[int] = []
    task_experts: dict[str, list[int]] = {}
    for idx_file in index_files:
        task_key = idx_file.stem.removeprefix("index_")
        indices = [int(line.strip()) for line in idx_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        task_experts[task_key] = indices
        for item in indices:
            if item not in history:
                history.append(item)
    return {
        "version": 1,
        "history_experts": history,
        "task_experts": task_experts,
        "task_router_weights": {},
        "task_anchors": {},
    }


def build_next_state(
    prev_state: dict[str, Any] | None,
    task_summary: Mapping[str, Any],
    *,
    task_id: int,
    expert_num: int,
    top_k: int = DEFAULT_TOP_K,
    gamma: float = DEFAULT_GAMMA,
    beta: float = DEFAULT_BETA,
) -> tuple[dict[str, Any], list[float]]:
    """Combine previous task history with current task stats and compute MMoE lambdas."""
    prev_history = [int(i) for i in (prev_state or {}).get("history_experts", [])]
    task_experts = dict((prev_state or {}).get("task_experts", {}))
    task_router_weights = dict((prev_state or {}).get("task_router_weights", {}))
    task_anchors = dict((prev_state or {}).get("task_anchors", {}))

    current_experts = [int(i) for i in task_summary["top_experts"]]
    momentum_weights = compute_momentum_weights(
        expert_num,
        current_experts,
        prev_history,
        gamma=gamma,
    )

    task_key = str(task_id)
    task_experts[task_key] = current_experts
    task_router_weights[task_key] = [float(v) for v in task_summary["router_weights"]]
    if task_summary.get("anchor") is not None:
        task_anchors[task_key] = [float(v) for v in task_summary["anchor"]]

    history_experts = sorted(set(prev_history) | set(current_experts))
    state = {
        "version": 1,
        "task_id": int(task_id),
        "expert_num": int(expert_num),
        "top_k": int(top_k),
        "gamma": float(gamma),
        "beta": float(beta),
        "current_experts": current_experts,
        "previous_history_experts": sorted(set(prev_history)),
        "history_experts": history_experts,
        "momentum_weights": momentum_weights,
        "expert_counts": [int(v) for v in task_summary["expert_counts"]],
        "tied_count": int(task_summary.get("tied_count", 0)),
        "router_tokens": int(task_summary.get("router_tokens", 0)),
        "task_experts": task_experts,
        "task_router_weights": task_router_weights,
        "task_anchors": task_anchors,
    }
    return state, momentum_weights


def save_clmoe_artifacts(
    output_dir: str | Path,
    state: Mapping[str, Any],
    task_summary: Mapping[str, Any],
) -> Path:
    """Persist ``clmoe_state.json`` plus official-compatible ``index_*.txt`` & ``value_counts_*.txt``."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    task_id = int(state["task_id"])

    index_path = directory / f"index_{task_id}.txt"
    index_path.write_text(
        "\n".join(str(idx) for idx in state["current_experts"]) + "\n",
        encoding="utf-8",
    )

    counts_lines: list[str] = []
    tied = int(task_summary.get("tied_count", 0))
    if tied > 0:
        counts_lines.append(f"-1:{tied}")
    for idx, count in enumerate(task_summary.get("expert_counts", [])):
        if int(count) > 0:
            counts_lines.append(f"{idx}:{int(count)}")
    counts_path = directory / f"value_counts_{task_id}.txt"
    counts_path.write_text(
        ("\n".join(counts_lines) + "\n") if counts_lines else "",
        encoding="utf-8",
    )

    state_path = directory / CLMOE_STATE_FILENAME
    tmp_path = directory / f"{CLMOE_STATE_FILENAME}.tmp"
    tmp_path.write_text(json.dumps(dict(state), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(state_path)
    return state_path


class CLMoEInferenceRouter:
    """Dual-Router MoE (RMoE) task-level routing state shared across all CL-MoE layers.

    During inference, the first CL-MoE layer (``is_anchor_layer=True``) matches the
    prefill prompt representation ``F(v)`` to the nearest learned task anchor ``R_t``
    (Paper Eq. 8) and caches ``G^T(t*)`` for all layers and subsequent autoregressive
    decoding tokens. Every CL-MoE layer then blends instance-level ``G^I(x)`` and
    task-level ``G^T(t*)`` with ``beta`` (Paper Eq. 9, default 0.5).
    """

    def __init__(
        self,
        *,
        expert_num: int,
        task_weights: torch.Tensor,
        task_anchors: torch.Tensor | None = None,
        task_keys: Sequence[str] = (),
        beta: float = DEFAULT_BETA,
    ) -> None:
        self.expert_num = int(expert_num)
        self.beta = float(beta)
        self.task_keys = tuple(task_keys)
        self.task_weights = task_weights.to(torch.float32)  # [M, E]
        self.mean_weights = self.task_weights.mean(dim=0, keepdim=True)  # [1, E]
        self.task_anchors = (
            F.normalize(task_anchors.to(torch.float32), p=2, dim=-1)
            if task_anchors is not None and task_anchors.numel() > 0
            else None
        )
        self._cached_weights: torch.Tensor | None = None
        self._last_selected_tasks: list[str] = []

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "CLMoEInferenceRouter | None":
        raw_weights = state.get("task_router_weights") or {}
        if not raw_weights:
            return None
        ordered_keys = sorted(raw_weights.keys(), key=lambda k: (int(k) if str(k).isdigit() else 0, str(k)))
        weights_list = [raw_weights[k] for k in ordered_keys]
        expert_num = int(state.get("expert_num") or len(weights_list[0]))
        task_weights = torch.tensor(weights_list, dtype=torch.float32)

        raw_anchors = state.get("task_anchors") or {}
        task_anchors = None
        if all(k in raw_anchors and raw_anchors[k] is not None for k in ordered_keys):
            anchors_list = [raw_anchors[k] for k in ordered_keys]
            if anchors_list and all(len(a) == len(anchors_list[0]) and len(a) > 0 for a in anchors_list):
                task_anchors = torch.tensor(anchors_list, dtype=torch.float32)

        beta = float(state.get("beta", DEFAULT_BETA))
        return cls(
            expert_num=expert_num,
            task_weights=task_weights,
            task_anchors=task_anchors,
            task_keys=ordered_keys,
            beta=beta,
        )

    def reset_cache(self) -> None:
        self._cached_weights = None
        self._last_selected_tasks = []

    def observe_anchor(self, hidden: torch.Tensor) -> None:
        """Select nearest task anchor ``t*`` on prefill (or first step) and cache ``G^T(t*)``."""
        with torch.no_grad():
            if self.task_anchors is None:
                batch = hidden.shape[0]
                self._cached_weights = self.mean_weights.to(hidden.device).expand(batch, -1).contiguous()
                self._last_selected_tasks = []
                return

            # On KV-cache decode steps (seq_len == 1), reuse the task selected during prefill.
            if hidden.ndim == 3 and hidden.shape[1] == 1 and self._cached_weights is not None:
                return

            if hidden.shape[-1] != self.task_anchors.shape[-1]:
                batch = hidden.shape[0]
                self._cached_weights = self.mean_weights.to(hidden.device).expand(batch, -1).contiguous()
                self._last_selected_tasks = []
                return

            x = hidden.detach().to(torch.float32)
            pooled = x.mean(dim=1) if x.ndim == 3 else x
            query = F.normalize(pooled, p=2, dim=-1)  # [B, D]
            anchors = self.task_anchors.to(device=query.device, dtype=torch.float32)  # [M, D]
            dists = torch.cdist(query, anchors, p=2)  # [B, M]
            nearest = dists.argmin(dim=-1)  # [B]
            weights = self.task_weights.to(device=query.device, dtype=torch.float32)
            self._cached_weights = weights[nearest]  # [B, E]
            if self.task_keys:
                self._last_selected_tasks = [self.task_keys[int(i)] for i in nearest.detach().cpu().tolist()]

    def current_weights(self, router: torch.Tensor) -> torch.Tensor:
        """Return task-level weights broadcastable to ``router`` ([B, T, E] or [B, E])."""
        batch = router.shape[0]
        cached = self._cached_weights
        if cached is None:
            w = self.mean_weights.to(device=router.device, dtype=router.dtype).expand(batch, -1)
        else:
            w = cached.to(device=router.device, dtype=router.dtype)
            if w.shape[0] != batch:
                if w.shape[0] == 1:
                    w = w.expand(batch, -1)
                elif batch % w.shape[0] == 0:
                    # Beam search expands each prompt across num_beams hypotheses.
                    w = w.repeat_interleave(batch // w.shape[0], dim=0)
                else:
                    w = self.mean_weights.to(device=router.device, dtype=router.dtype).expand(batch, -1)
        if router.ndim == 3:
            return w.unsqueeze(1)
        return w

    def blend(self, instance_router: torch.Tensor) -> torch.Tensor:
        """Blend instance-level ``G^I(x)`` and task-level ``G^T(t*)`` (Paper Eq. 9)."""
        w_task = self.current_weights(instance_router)
        return self.beta * instance_router + (1.0 - self.beta) * w_task

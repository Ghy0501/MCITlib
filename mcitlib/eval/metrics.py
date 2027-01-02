# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Paper-compatible MFT/MFN/MAA/BWT from a lower-triangular accuracy matrix."""
from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence


def method_accuracy_dir(result_dir: Path, method: str) -> Path:
    """Resolve the scored outputs for the method, including retrospective routing."""
    if method == "mrlora" and result_dir.name in {"UCIT", "DCL"}:
        return result_dir.with_name(result_dir.name + "_router")
    return result_dir


def _validate_matrix(matrix: Sequence[Sequence[Any]]) -> list[list[float]]:
    if not matrix:
        raise ValueError("accuracy matrix is empty")
    result: list[list[float]] = []
    for index, row in enumerate(matrix):
        if len(row) != index + 1:
            raise ValueError(
                f"matrix must be lower triangular: row {index} has {len(row)} values, expected {index + 1}"
            )
        converted = [float(value) for value in row]
        if not all(math.isfinite(value) for value in converted):
            raise ValueError(f"matrix row {index} contains a non-finite value")
        result.append(converted)
    return result


def continual_metrics(matrix: Sequence[Sequence[Any]]) -> dict[str, float]:
    """Compute the four metrics using percentages and the paper's matrix layout.

    A[i][j] is measured after learning task i; rows and columns are zero-based.
    """
    values = _validate_matrix(matrix)
    task_count = len(values)
    final = values[-1]
    bwt = 0.0 if task_count == 1 else math.fsum(
        final[j] - values[j][j] for j in range(task_count - 1)
    ) / (task_count - 1)
    return {
        "mft": math.fsum(values[index][index] for index in range(task_count)) / task_count,
        "mfn": math.fsum(final) / task_count,
        "maa": math.fsum(math.fsum(row) / len(row) for row in values) / task_count,
        "bwt": bwt,
    }


def _parse_result_text(path: Path) -> float:
    text = path.read_text(encoding="utf-8")
    for label in ("Accuracy", "Average"):
        match = re.search(rf"(?m)^{re.escape(label)}:\s*(-?\d+(?:\.\d+)?)\s*%?\s*$", text)
        if match:
            return float(match.group(1))
    match = re.search(r"Final_score_dict:\s*(\{.*\})", text)
    if match:
        values = ast.literal_eval(match.group(1))
        if "Final Score Norm" in values:
            return float(values["Final Score Norm"])
    raise ValueError(f"no supported accuracy value in {path}")


def _validate_expected_tasks(
    matrix: list[list[float]],
    loaded_tasks: list[str],
    expected_tasks: Sequence[str] | None,
) -> list[str]:
    if expected_tasks is None:
        return loaded_tasks
    expected = list(expected_tasks)
    if len(matrix) != len(expected):
        raise ValueError(f"expected {len(expected)} tasks ({expected}) but matrix has {len(matrix)} stages")
    if loaded_tasks and loaded_tasks != expected:
        raise ValueError(f"matrix tasks {loaded_tasks} do not match expected benchmark tasks {expected}")
    return expected


def matrix_from_results(root: str | Path, tasks: Sequence[str] | None = None) -> tuple[list[list[float]], list[str]]:
    """Recover A[i][j] from CoIN result directories, requiring every j <= i."""
    root = Path(root)
    for filename in ("matrix.json", "accuracy_matrix.json"):
        candidate = root / filename
        if candidate.is_file():
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            matrix = _validate_matrix(payload["matrix"] if isinstance(payload, dict) else payload)
            loaded_tasks = list(payload.get("tasks", [])) if isinstance(payload, dict) else []
            return matrix, _validate_expected_tasks(matrix, loaded_tasks, tasks)
    search_root = root / "each_dataset" if (root / "each_dataset").is_dir() else root
    cells: dict[tuple[int, int], float] = {}
    task_names = list(tasks or [])
    for result in sorted(search_root.rglob("Result.text")):
        parts = result.parts
        stage_match = next(
            (match for part in result.relative_to(search_root).parts if (match := re.fullmatch(r".+-task(\d+)", part))),
            None,
        )
        if stage_match is None:
            continue
        stage = int(stage_match.group(1))
        try:
            dataset_index = parts.index("each_dataset") + 1
            task_name = parts[dataset_index]
        except (ValueError, IndexError):
            if tasks is None:
                raise ValueError(f"cannot infer task name from {result}; pass tasks explicitly")
            task_name = next((name for name in tasks if name in parts), None)
            if task_name is None:
                raise ValueError(f"cannot infer task name from {result}")
        if task_name not in task_names:
            task_names.append(task_name)
        column = task_names.index(task_name)
        key = (stage - 1, column)
        value = _parse_result_text(result)
        if key in cells and cells[key] != value:
            raise ValueError(f"conflicting accuracies for matrix cell {key}: {cells[key]} vs {value}")
        cells[key] = value
    if not cells:
        raise FileNotFoundError(f"no CoIN Result.text or matrix JSON found under {root}")
    task_count = max(stage for stage, _ in cells) + 1
    if tasks is not None and len(tasks) != task_count:
        raise ValueError(f"expected {len(tasks)} tasks but results contain {task_count} stages")
    if not task_names:
        raise ValueError("no task names found")
    if len(task_names) != task_count:
        raise ValueError(f"found {len(task_names)} task names for {task_count} stages")
    matrix = []
    missing = []
    for row in range(task_count):
        values = []
        for column in range(row + 1):
            if (row, column) not in cells:
                missing.append([row, column])
            else:
                values.append(cells[row, column])
        matrix.append(values)
    if missing:
        raise ValueError(f"incomplete lower-triangular accuracy matrix; missing cells: {missing}")
    return _validate_matrix(matrix), task_names


def _infer_benchmark_tasks(path: Path) -> tuple[str, ...]:
    from ..registry import CONTINUAL_BENCHMARKS

    aliases_by_id: dict[str, tuple[str, ...]] = {
        "ucit": ("ucit",),
        "mllm_dcl": ("mllm_dcl", "mllm-dcl", "dcl"),
        "mllm_acl": ("mllm_acl", "mllm-acl", "acl"),
        "cl_vista": ("cl_vista", "cl-vista", "clvista"),
    }
    by_id = {item.id: item for item in CONTINUAL_BENCHMARKS}

    def _match_component(component: str) -> tuple[str, ...] | None:
        norm = component.strip().lower()
        if not norm:
            return None
        base = re.sub(r"[_-]router$", "", norm)
        for bench_id, aliases in aliases_by_id.items():
            if norm in aliases or base in aliases:
                return by_id[bench_id].tasks
        tokens = set(re.split(r"[^a-z0-9]+", base))
        for bench_id, aliases in aliases_by_id.items():
            for alias in aliases:
                if ("_" in alias or "-" in alias) and alias in base:
                    return by_id[bench_id].tasks
                if alias in tokens:
                    return by_id[bench_id].tasks
        return None

    for part in reversed(path.parts):
        matched = _match_component(part)
        if matched is not None:
            return matched
    raise ValueError("cannot infer task order; pass --benchmark or use matrix.json with tasks")


def metrics_from_path(path: str | Path, tasks: Sequence[str] | None = None) -> dict[str, Any]:
    path = Path(path)
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        matrix = _validate_matrix(payload["matrix"] if isinstance(payload, dict) else payload)
        loaded_tasks = list(payload.get("tasks", [])) if isinstance(payload, dict) else []
        task_names = _validate_expected_tasks(matrix, loaded_tasks, tasks)
    elif path.is_dir():
        has_matrix_json = any((path / name).is_file() for name in ("matrix.json", "accuracy_matrix.json"))
        if tasks is None and has_matrix_json:
            matrix, task_names = matrix_from_results(path, None)
            if not task_names:
                task_names = _validate_expected_tasks(matrix, task_names, _infer_benchmark_tasks(path))
        else:
            if tasks is None:
                tasks = _infer_benchmark_tasks(path)
            matrix, task_names = matrix_from_results(path, tasks)
    else:
        raise FileNotFoundError(f"metrics input does not exist: {path}")
    return {"source": str(path), "tasks": task_names, "matrix": matrix, "metrics": continual_metrics(matrix)}

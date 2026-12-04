# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Expand the compact, declarative method configuration into the legacy shape.

The on-disk command templates contain ordered argv, and each command supplies
only its deviations. No shell parsing or sorting is involved in expansion.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .loader import deep_merge, read_yaml

FORMAT = "mcitlib-method-v1"
REFERENCE = re.compile(r"@\{([a-zA-Z0-9_.]+)\}")


def _lookup(context: dict[str, Any], name: str) -> Any:
    value: Any = context
    for key in name.split("."):
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"unknown configuration reference: {name}")
        value = value[key]
    if not isinstance(value, (str, int, float, bool)):
        raise ValueError(f"configuration reference is not a scalar: {name}")
    return value


def _interpolate(value: Any, context: dict[str, Any]) -> Any:
    if isinstance(value, str):
        return REFERENCE.sub(lambda m: str(_lookup(context, m.group(1))), value)
    if isinstance(value, list):
        return [_interpolate(item, context) for item in value]
    if isinstance(value, dict):
        return {key: _interpolate(item, context) for key, item in value.items()}
    return value


def _option_positions(argv: list[str]) -> dict[str, int]:
    """Identify option values, distinguishing repeated flags as --flag#2, etc."""
    positions: dict[str, int] = {}
    counts: dict[str, int] = {}
    index = 0
    while index < len(argv):
        token = argv[index]
        if token.startswith("--") and "=" not in token and index + 1 < len(argv) and not argv[index + 1].startswith("--"):
            counts[token] = counts.get(token, 0) + 1
            key = token if counts[token] == 1 else f"{token}#{counts[token]}"
            positions[key] = index + 1
            index += 1
        index += 1
    return positions


def _parse_options(tokens: list[str]) -> tuple[dict[str, Any], list[str]]:
    """Reconstruct the historical inspection fields from the canonical argv."""
    options: dict[str, Any] = {}
    positional: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if not token.startswith("--"):
            positional.append(token)
            index += 1
            continue
        key_value = token[2:]
        if "=" in key_value:
            key, value = key_value.split("=", 1)
            index += 1
        elif index + 1 < len(tokens) and not tokens[index + 1].startswith("--"):
            key, value = key_value, tokens[index + 1]
            index += 2
        else:
            key, value = key_value, True
            index += 1
        if key in options:
            previous = options[key]
            options[key] = previous + [value] if isinstance(previous, list) else [previous, value]
        else:
            options[key] = value
    return options, positional


def _expand_template_argv(name: Any, templates: dict[str, Any], fragments: dict[str, Any]) -> list[str]:
    """Validate and assemble raw argv tokens from a command template."""
    if not isinstance(name, str) or name not in templates:
        raise ValueError(f"unknown command template: {name}")
    template = templates[name]
    if not isinstance(template, dict) or not isinstance(template.get("argv"), list):
        raise ValueError(f"command template {name} argv must be a list")
    argv: list[str] = []
    for item in template["argv"]:
        if isinstance(item, str):
            argv.append(item)
        elif isinstance(item, dict) and set(item) == {"use"}:
            fragment_name = item["use"]
            if not isinstance(fragment_name, str) or fragment_name not in fragments:
                raise ValueError(f"unknown command fragment {fragment_name!r} in template {name}")
            fragment = fragments[fragment_name]
            if (not isinstance(fragment, list) or not fragment or
                    any(not isinstance(part, str) or not part for part in fragment)):
                raise ValueError(f"command fragment {fragment_name} in template {name} must be a non-empty string list")
            argv.extend(fragment)
        else:
            raise ValueError(f"invalid command fragment in template {name}: {item!r}")
    return argv


def _record(record: dict[str, Any], templates: dict[str, Any], fragments: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    name = record.get("template")
    argv = _expand_template_argv(name, templates, fragments)
    positions = _option_positions(argv)
    overrides = record.get("set", {})
    if not isinstance(overrides, dict):
        raise ValueError(f"command overrides for {name} must be a mapping")
    for key, value in overrides.items():
        if key not in positions:
            raise ValueError(f"unknown option {key!r} in command template {name}")
        argv[positions[key]] = value
    argv = _interpolate(argv, context)
    if not argv or any(not isinstance(item, str) or not item for item in argv):
        raise ValueError(f"command template {name} must expand to non-empty string argv")
    result: dict[str, Any] = {"argv": argv}
    if argv[0] == "deepspeed":
        entry_index = next((i for i, value in enumerate(argv) if value.endswith(".py")), None)
        result["launcher"] = _parse_options(argv[1:entry_index])[0] if entry_index is not None else {}
        result["entry"] = argv[entry_index] if entry_index is not None else None
        result["args"], result["positional"] = _parse_options(argv[entry_index + 1:]) if entry_index is not None else ({}, [])
    else:
        result["args"], result["positional"] = _parse_options(argv[1:])
    result.update(_interpolate({key: value for key, value in record.items() if key not in {"template", "set"}}, context))
    return result


def _merge_env(base_env: dict[str, Any] | None, role_key: str) -> dict[str, str] | None:
    if not isinstance(base_env, dict):
        return None
    env = base_env.get(role_key)
    return dict(env) if isinstance(env, dict) and env else None


def _expand_eval_matrix(
    benchmark: str,
    task_key: str,
    task_id: int,
    matrix_cfg: dict[str, Any],
    task_matrix: dict[str, Any],
    datasets: dict[str, Any],
    templates: dict[str, Any],
    fragments: dict[str, Any],
    context: dict[str, Any],
) -> list[dict[str, Any]]:
    """Expand a declarative eval_matrix specification into ordered eval_commands."""
    if not isinstance(matrix_cfg, dict):
        raise ValueError(f"{benchmark}/{task_key}: eval_matrix requires a benchmark-level eval_matrix section")
    if not isinstance(task_matrix, dict):
        raise ValueError(f"{benchmark}/{task_key}: task eval_matrix must be a mapping")

    if "domains" in task_matrix:
        domain_keys = list(task_matrix["domains"])
    else:
        mode = task_matrix.get("mode", matrix_cfg.get("mode", "lower_triangular"))
        if mode == "lower_triangular":
            domain_keys = [f"task_{idx}" for idx in range(1, task_id + 1)]
        elif mode == "diagonal":
            domain_keys = [task_key]
        else:
            raise ValueError(f"{benchmark}/{task_key}: unknown eval_matrix mode {mode!r}")
        skip = set(task_matrix.get("skip", ()))
        if skip:
            domain_keys = [key for key in domain_keys if key not in skip]

    num_chunks = int(task_matrix.get("num_chunks", matrix_cfg.get("num_chunks", 2)))
    default_chunks = list(task_matrix.get("chunk_order", matrix_cfg.get("chunk_order", list(range(num_chunks)))))
    order_step = int(task_matrix.get("order_step", matrix_cfg.get("order_step", 4)))
    flip_set = set(task_matrix.get("flip_chunks", ()))
    start_order = task_matrix.get("start_order")
    orders_override = task_matrix.get("orders")
    per_domain = matrix_cfg.get("domains", {})
    cells_override = task_matrix.get("cells", {})

    records: list[dict[str, Any]] = []
    for idx, dkey in enumerate(domain_keys):
        if dkey not in datasets:
            raise ValueError(f"{benchmark}/{task_key}: unknown eval_matrix domain {dkey!r}")
        dspec = per_domain.get(dkey, {})
        cspec = cells_override.get(dkey, {})
        model_tmpl = cspec.get("model", dspec.get("model", task_matrix.get("model", matrix_cfg.get("model"))))
        if "scorer" in cspec:
            scorer_tmpl = cspec["scorer"]
        elif "scorer" in dspec:
            scorer_tmpl = dspec["scorer"]
        else:
            scorer_tmpl = task_matrix.get("scorer", matrix_cfg.get("scorer"))

        cell_chunks = list(cspec["chunk_order"]) if "chunk_order" in cspec else (
            list(reversed(default_chunks)) if dkey in flip_set else list(default_chunks)
        )
        n_cmds = len(cell_chunks) + (1 if scorer_tmpl else 0)
        if "orders" in cspec:
            cell_orders = list(cspec["orders"])
        elif isinstance(orders_override, dict) and dkey in orders_override:
            cell_orders = list(orders_override[dkey])
        elif isinstance(orders_override, list):
            entry = orders_override[idx]
            cell_orders = [int(entry) + j for j in range(n_cmds)] if isinstance(entry, int) else list(entry)
        elif start_order is not None:
            base_order = int(start_order) + idx * order_step
            cell_orders = [base_order + j for j in range(n_cmds)]
        else:
            raise ValueError(f"{benchmark}/{task_key}/{dkey}: eval_matrix missing start_order or orders")
        if len(cell_orders) != n_cmds:
            raise ValueError(f"{benchmark}/{task_key}/{dkey}: expected {n_cmds} orders, got {len(cell_orders)}")

        eval_base = {**datasets[dkey], "num_chunks": num_chunks}
        m_positions = _option_positions(_expand_template_argv(model_tmpl, templates, fragments))
        env_cfg = cspec.get("env", task_matrix.get("env", dspec.get("env", matrix_cfg.get("env"))))

        for ci, chunk_idx in enumerate(cell_chunks):
            chunk_ctx = {**context, "eval": {**eval_base, "chunk_idx": chunk_idx}}
            set_map: dict[str, str] = {}
            for opt, expr in (
                ("--question-file", "@{eval.data_config.test_path}"),
                ("--image-folder", "@{eval.data_config.test_folder}"),
                ("--answers-file", "@{task.eval_config.result_path}/@{eval.task_name}/@{task.eval_config.stage}/@{eval.num_chunks}_@{eval.chunk_idx}.jsonl"),
                ("--chunk-idx", "@{eval.chunk_idx}"),
            ):
                if opt in m_positions:
                    set_map[opt] = expr
            for extra in (matrix_cfg.get("model_set"), dspec.get("model_set"), task_matrix.get("model_set"), cspec.get("model_set")):
                if isinstance(extra, dict):
                    set_map.update(extra)
            rec: dict[str, Any] = {
                "template": model_tmpl,
                "kind": "eval",
                "order": cell_orders[ci],
                "set": _interpolate(set_map, chunk_ctx),
            }
            chunk_env = _merge_env(env_cfg, f"chunk_{chunk_idx}")
            if chunk_env is not None:
                rec["env"] = chunk_env
            records.append(_record(rec, templates, fragments, context))

        if scorer_tmpl:
            scorer_ctx = {**context, "eval": eval_base}
            s_positions = _option_positions(_expand_template_argv(scorer_tmpl, templates, fragments))
            set_map = {}
            for opt, expr in (
                ("--annotation-file", "@{eval.data_config.test_path}"),
                ("--result-file", "@{task.eval_config.result_path}/@{eval.task_name}/@{task.eval_config.stage}/merge.jsonl"),
                ("--output-dir", "@{task.eval_config.result_path}/@{eval.task_name}/@{task.eval_config.stage}"),
            ):
                if opt in s_positions:
                    set_map[opt] = expr
            for extra in (matrix_cfg.get("scorer_set"), dspec.get("scorer_set"), task_matrix.get("scorer_set"), cspec.get("scorer_set")):
                if isinstance(extra, dict):
                    set_map.update(extra)
            rec = {
                "template": scorer_tmpl,
                "kind": "eval",
                "order": cell_orders[len(cell_chunks)],
                "set": _interpolate(set_map, scorer_ctx),
            }
            scorer_env = _merge_env(env_cfg, "scorer")
            if scorer_env is not None:
                rec["env"] = scorer_env
            records.append(_record(rec, templates, fragments, context))
    return records


def expand_method(root: Path, compact: dict[str, Any]) -> dict[str, Any]:
    """Return the historical method mapping; malformed references fail eagerly."""
    common = read_yaml(root / "common/tasks.yaml")
    command_library = read_yaml(root / "common/commands.yaml")
    templates = command_library["templates"]
    fragments = command_library.get("fragments", {})
    provenance = read_yaml(root / "common/provenance.yaml")
    result = {k: v for k, v in compact.items() if k not in {"format", "source_metadata", "overrides", "router"}}
    result["source_metadata"] = {
        benchmark: deep_merge(provenance, compact.get("source_metadata", {}).get(benchmark, {}))
        for benchmark in compact["overrides"]["llava"]
    }
    result["overrides"] = {"llava": {}}

    def expand_task(
        benchmark: str,
        task_key: str,
        spec: dict[str, Any],
        defaults: dict[str, Any],
        matrix_cfg: dict[str, Any] | None,
        router: bool,
    ) -> dict[str, Any]:
        datasets = common["benchmarks"][benchmark]["tasks"]
        dataset = datasets[task_key]
        context: dict[str, Any] = {
            "method": result,
            "benchmark": common["benchmarks"][benchmark],
            "datasets": datasets,
            "task": {"task_id": dataset["task_id"], "task_name": dataset["task_name"]},
            "split": {"train": "train_router" if router else "train", "eval": "eval_router" if router else "eval"},
        }
        base = deep_merge(common["task"], dataset)
        base = deep_merge(base, defaults)
        ignored = {"train_command", "eval_commands", "eval_matrix", "extra_commands", "other_commands"}
        ordinary = {k: v for k, v in spec.items() if k not in ignored}
        task = _interpolate(deep_merge(base, ordinary), context)
        context["task"] = task
        if "eval_matrix" in spec and "eval_commands" in spec:
            raise ValueError(f"{benchmark}/{task_key}: cannot specify both eval_matrix and eval_commands")
        for key in ("train_command", "eval_commands", "extra_commands", "other_commands"):
            if key in spec:
                records = spec[key]
                task[key] = _record(records, templates, fragments, context) if key == "train_command" else [
                    _record(record, templates, fragments, context) for record in records
                ]
        if "eval_matrix" in spec:
            task["eval_commands"] = _expand_eval_matrix(
                benchmark, task_key, dataset["task_id"],
                matrix_cfg or {}, spec["eval_matrix"], datasets, templates, fragments, context,
            )
        return task

    def expand_benchmark(benchmark: str, values: dict[str, Any], router: bool) -> dict[str, Any]:
        defaults = values.get("task_defaults", {})
        matrix_cfg = values.get("eval_matrix")
        expanded: dict[str, Any] = {}
        for key, spec in values.items():
            if key in {"task_defaults", "eval_matrix"}:
                continue
            if key == "pre_commands":
                context = {"method": result, "benchmark": common["benchmarks"][benchmark],
                           "datasets": common["benchmarks"][benchmark]["tasks"]}
                expanded[key] = [_record(record, templates, fragments, context) for record in spec]
            elif key.startswith("task_"):
                expanded[key] = expand_task(benchmark, key, spec, defaults, matrix_cfg, router)
            else:
                expanded[key] = spec
        return expanded

    for benchmark, values in compact["overrides"]["llava"].items():
        result["overrides"]["llava"][benchmark] = expand_benchmark(benchmark, values, False)
    if "router" in compact:
        router = compact["router"]
        result["router"] = {key: value for key, value in router.items() if key != "benchmarks"}
        result["router"]["benchmarks"] = {}
        for benchmark, values in router["benchmarks"].items():
            item = {key: value for key, value in values.items() if key != "tasks"}
            item["tasks"] = expand_benchmark(benchmark, values["tasks"], True)
            result["router"]["benchmarks"][benchmark] = item
    return result

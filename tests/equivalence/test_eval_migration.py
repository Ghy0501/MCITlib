# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""B4: migrated evaluation sources preserve each method's v3 implementation."""
from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path
from typing import Any

from mcitlib.backbones.llava.eval_runners.coin import _hooks as runner_hooks
from mcitlib.registry import BENCHMARKS, get_method
from mcitlib.runner import build_sequence_commands
from tests.equivalence import V3_METHOD_IDS

COiN_IMPORT = "from llava.eval.CoIN.coin_utils import get_model_name_from_path"
MCIT_IMPORT = "from mcitlib.backbones.llava.eval_runners.coin.coin_utils import get_model_name_from_path"
# v3 imported the per-method peft fork; v4 has one shared SMoLoRA tuner.
SMOLORA_V3_IMPORT = "from CoIN.peft.tuners.smolora import SMoLoraLinear"
SMOLORA_V4_IMPORT = "from mcitlib.tuners.mcit_separable_expert_lora import MCITSeparableExpertLoraLinear as SMoLoraLinear"

PARAMETERIZED_BASES = {
    "model_ai2d",
    "model_fin",
    "model_math",
    "model_ocr",
    "model_others",
    "model_pvqa",
    "model_sat",
}
SCORER_CONSOLIDATED = {"eval_caption", "eval_deepseek_r1"}


def _without_added_headers(text: str) -> str:
    lines = text.splitlines()
    while lines and (not lines[0] or lines[0].startswith((
        "# SPDX-License-Identifier:", "# Copyright (c) 2025-2026 MCITlib authors",
    ))):
        lines.pop(0)
    return "\n".join(lines).rstrip()


# v3 files that put their own directory on sys.path; removed in v4 (no hard-coded paths).
V3_PATH_HACK = re.compile(r"^sys\.path\.append\('/your_path/[^']*'\)\n", re.MULTILINE)


def _source_text(path: Path) -> str:
    text = path.read_text().replace(COiN_IMPORT, MCIT_IMPORT).replace(SMOLORA_V3_IMPORT, SMOLORA_V4_IMPORT)
    return _without_added_headers(V3_PATH_HACK.sub("", text))


def _strip_docstrings_and_openai(node: ast.AST) -> ast.AST:
    for child in ast.walk(node):
        body = getattr(child, "body", None)
        if isinstance(body, list):
            filtered = []
            for idx, stmt in enumerate(body):
                if (
                    idx == 0
                    and isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                ):
                    continue
                if isinstance(stmt, ast.ImportFrom) and stmt.module == "openai":
                    continue
                filtered.append(stmt)
            child.body = filtered
    return node


def _normalise_scorer_source(text: str, *, caption_loader_fix: bool = False) -> str:
    # Ignore comments, docstrings, and eager vs lazy `from openai import OpenAI`.
    tree = _strip_docstrings_and_openai(ast.parse(text))
    if caption_loader_fix:
        # 66408cd: captions need not carry category_id. Compare the rest of the
        # scorer exactly; tests/unit/test_eval_caption.py exercises the new loader.
        helper = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_load_caption_coco"]
        assert len(helper) == 1
        tree.body.remove(helper[0])
        evaluate = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "eval_single")
        expected = ast.parse("coco = _load_caption_coco(annotation_file)").body[0]
        assert ast.dump(evaluate.body[0]) == ast.dump(expected)
        evaluate.body[0] = ast.parse("coco = COCO(annotation_file)").body[0]
    return ast.dump(tree)


def _extract_cli_options(source_text: str) -> dict[str, Any]:
    """Parse static parser.add_argument(flag, ..., default=VAL) options from source AST."""
    tree = ast.parse(source_text)
    options: dict[str, Any] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and node.args[0].value.startswith("--")
        ):
            flag = node.args[0].value
            default: Any = None
            for kw in node.keywords:
                if kw.arg == "default":
                    try:
                        default = ast.literal_eval(kw.value)
                    except (ValueError, SyntaxError):
                        default = ast.unparse(kw.value)
            options[flag] = default
    return options


def _eval_delegate_hooks(target_text: str) -> tuple[str, runner_hooks.RunnerHooks]:
    tree = ast.parse(target_text)
    base_name = ""
    hook_node: ast.AST | None = None
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "mcitlib.backbones.llava.eval_runners.coin":
            base_name = node.names[0].name
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "HOOKS":
                    hook_node = node.value
    assert base_name in PARAMETERIZED_BASES, f"unexpected base module in delegate: {base_name!r}"
    assert hook_node is not None, "delegate missing HOOKS assignment"
    ns = {name: getattr(runner_hooks, name) for name in dir(runner_hooks) if not name.startswith("_")}
    hooks = eval(compile(ast.Expression(hook_node), "<delegate>", "eval"), {"__builtins__": {}}, ns)  # noqa: S307
    assert isinstance(hooks, runner_hooks.RunnerHooks)
    return base_name, hooks


def _parser_options_for_coin_base(base_path: Path, hooks: runner_hooks.RunnerHooks | None) -> dict[str, Any]:
    base_opts = _extract_cli_options(base_path.read_text())
    if "--temperature" in base_opts and base_path.stem == "model_others":
        base_opts["--temperature"] = (
            hooks.default_temperature if (hooks is not None and hooks.default_temperature is not None) else 0.2
        )
    if hooks is not None and hooks.add_args is not None:
        parser = argparse.ArgumentParser()
        hooks.add_args(parser)
        for action in parser._actions:
            for opt in action.option_strings:
                if opt.startswith("--") and opt != "--help":
                    base_opts[opt] = action.default
    return base_opts


def _assert_hooks_match_method(method_id: str, leaf: str, hooks: runner_hooks.RunnerHooks | None, v3_text: str) -> None:
    if method_id in {"disco", "hide"}:
        assert hooks == (runner_hooks.DISCO_HIDE_OCR_HOOKS if leaf == "model_ocr" else runner_hooks.DISCO_HIDE_HOOKS)
    elif method_id == "modalprompt":
        assert hooks is not None and hooks.use_coin_model_name is False
        assert hooks.load_model is not None
        assert (hooks.default_temperature == 0) == (leaf == "model_others")
    elif method_id in {"sefe", "keeplora"} and leaf in {"model_ai2d", "model_fin", "model_pvqa", "model_others"}:
        expected = runner_hooks.T437_OTHERS_HOOKS if leaf == "model_others" else runner_hooks.T437_DIRECT_HOOKS
        assert hooks == expected
    elif method_id == "pclr":
        assert hooks == runner_hooks.PCLR_HOOKS
    elif method_id == "smolora":
        assert hooks == (runner_hooks.SMOLORA_OCR_HOOKS if leaf == "model_ocr" else runner_hooks.SMOLORA_HOOKS)
    elif method_id in {"clmoe", "moelora", "sefe"} and leaf == "model_ocr":
        assert hooks == runner_hooks.COIN_OCR_HOOKS
    else:
        assert hooks is None
    if leaf == "model_ocr" and MCIT_IMPORT in _source_text_coin_flag(v3_text):
        assert hooks is None or hooks.use_coin_model_name is True


def _source_text_coin_flag(v3_text: str) -> str:
    return v3_text.replace(COiN_IMPORT, MCIT_IMPORT)


def test_eval_files_match_their_method_specific_v3_sources(repo_root: Path, v3_root: Path) -> None:
    checked: set[tuple[str, str]] = set()
    coin_dir = repo_root / "mcitlib/backbones/llava/eval_runners/coin"
    groups = [(get_method(name), benchmark, "train") for name in V3_METHOD_IDS for benchmark in BENCHMARKS]
    mrlora = get_method("mrlora")
    groups.extend((mrlora, benchmark, "router") for benchmark in BENCHMARKS)
    for method, benchmark, sequence in groups:
        commands = build_sequence_commands(
            repo_root / "configs", "llava", method.id, benchmark.id,
            only_eval=True, sequence=sequence,
        )
        for command in commands:
            if command.metadata.get("merge_chunks"):
                continue
            source_module = command.metadata["source_eval_module"]
            key = (method.id, source_module)
            if key in checked:
                continue
            checked.add(key)
            source = v3_root / "LLaVA" / method.v3_dir / Path(*source_module.split("."))
            source = source.with_suffix(".py")
            if not source.is_file() and source_module.startswith("llava.eval.ModalPrompt."):
                # AR-6: the module named by v3's ModalPrompt scripts does not exist in v3; its own
                # tree keeps the same scorer one level up (llava/eval/<leaf>.py).
                leaf = source_module.rsplit(".", 1)[1]
                source = v3_root / "LLaVA" / method.v3_dir / "llava/eval" / f"{leaf}.py"
                assert source.is_file(), source
                shared_copy = v3_root / "LLaVA/LoRA-FT/llava/eval/CoIN" / f"{leaf}.py"
                assert source.read_bytes() == shared_copy.read_bytes(), f"{leaf}: ModalPrompt scorer differs from CoIN's"
            elif not source.is_file():
                # KeepLoRA relies on the shared conversion implementation.
                source = v3_root / "LLaVA/LoRA-FT" / Path(*source_module.split("."))
                source = source.with_suffix(".py")
            target_module = command.metadata["eval_target"]
            target = repo_root / Path(*target_module.split("."))
            target = target.with_suffix(".py")
            assert source.is_file(), source
            assert target.is_file(), target

            target_text = target.read_text()
            if "TARGET_MODULE = " in target_text:
                m = re.search(r"TARGET_MODULE = \"([^\"]+)\"", target_text)
                assert m is not None
                backed = repo_root / Path(*m.group(1).split(".")).with_suffix(".py")
                assert backed.is_file(), backed
                assert _normalise_scorer_source(
                    _source_text(backed), caption_loader_fix=backed.stem == "eval_caption",
                ) == _normalise_scorer_source(_source_text(source)), f"{method.id}: {source_module}"
                continue

            if target.stem in SCORER_CONSOLIDATED and (target.parent == coin_dir or target.stem == "eval_caption"):
                assert _normalise_scorer_source(
                    _source_text(target), caption_loader_fix=target.stem == "eval_caption",
                ) == _normalise_scorer_source(_source_text(source)), f"{method.id}: {source_module}"
                continue

            if target.parent == coin_dir and target.stem in PARAMETERIZED_BASES:
                v3_opts = _extract_cli_options(source.read_text())
                v4_opts = _parser_options_for_coin_base(target, None)
                assert v4_opts == v3_opts, f"{method.id}: {source_module} CLI diff {v4_opts} vs {v3_opts}"
                continue

            if "eval_runners.coin._hooks" in target_text:
                base_name, hooks = _eval_delegate_hooks(target_text)
                v3_opts = _extract_cli_options(source.read_text())
                v4_opts = _parser_options_for_coin_base(coin_dir / f"{base_name}.py", hooks)
                assert v4_opts == v3_opts, f"{method.id}: {source_module} CLI diff {v4_opts} vs {v3_opts}"
                _assert_hooks_match_method(method.id, base_name, hooks, source.read_text())
                continue

            assert _source_text(target) == _source_text(source), f"{method.id}: {source_module}"
    assert len(checked) == 178 + 9, len(checked)  # + ModalPrompt UCIT/DCL evaluation modules


def test_router_scripts_only_change_the_configurable_results_root(repo_root: Path, v3_root: Path) -> None:
    for benchmark, source_name in (("ucit", "UCIT"), ("mllm_dcl", "DCL"), ("mllm_acl", "ACL")):
        target = repo_root / f"mcitlib/methods/_mrlora/router_results/{benchmark.split('_')[-1]}.py"
        source = v3_root / f"LLaVA/MR-LoRA/scripts/{source_name}_extract_router_result.py"
        expected = source.read_text()
        v3_names = {"UCIT": "UCIT", "DCL": "DCL", "ACL": "MLLM-ACL"}
        # AR-8: v3's ACL extraction reads results/MLLM-ACL while the ACL evaluation writes results/ACL.
        v4_names = {"UCIT": "UCIT", "DCL": "DCL", "ACL": "ACL"}
        old = f'"/your_path/MCITlib_v3/LLaVA/MR-LoRA/results/{v3_names[source_name]}/each_dataset"'
        new = f'os.path.join(os.environ.get("MCITLIB_RESULTS_ROOT", os.path.join(os.getcwd(), "results")), "{v4_names[source_name]}", "each_dataset")'
        if source_name == "DCL":
            old = old.replace('"/your_path', 'BASE_PATH = "/your_path')
            new = "BASE_PATH = " + new
        else:
            old = "    base_path = " + old
            new = "    base_path = " + new
        assert old in expected
        expected = expected.replace(old, new)
        assert _without_added_headers(target.read_text()) == _without_added_headers(expected)

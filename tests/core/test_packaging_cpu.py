# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Check checkout relocation, wheel contents, and bundled third-party licenses."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def _copy_build_tree(repo_root: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("mcitlib", "configs", "third_party", "licenses", "docs"):
        shutil.copytree(repo_root / name, dest / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("README.md", "pyproject.toml", "LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copy2(repo_root / name, dest / name)


def test_copied_checkout_and_wheel_do_not_pick_up_other_packages(repo_root: Path, tmp_path: Path) -> None:
    copy = tmp_path / "independent-project"
    _copy_build_tree(repo_root, copy)
    unrelated = copy / "mcitlib_extra"
    unrelated.mkdir()
    (unrelated / "__init__.py").write_text("# unrelated package\n", encoding="utf-8")
    workspace = copy / "mcitlib/.workspaces/snapshot/mcitlib"
    workspace.mkdir(parents=True)
    (workspace / "__init__.py").write_text("# development snapshot\n", encoding="utf-8")

    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH" and not key.startswith("MCITLIB_")}
    env.update(PYTHONPATH=str(copy), PYTHONDONTWRITEBYTECODE="1")
    where = subprocess.run([sys.executable, "-c", "import mcitlib; print(mcitlib.__file__)"], cwd=tmp_path,
                           env=env, check=True, capture_output=True, text=True)
    assert Path(where.stdout.strip()).resolve() == copy / "mcitlib/__init__.py"
    executable = str(Path(sys.executable).parent / "mcitlib")
    command = subprocess.run([executable, "train", "--method", "lora_ft", "--benchmark", "ucit", "--task", "1",
                              "--dry-run"], cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
    assert str(copy / "configs/deepspeed/zero2.json") in command.stdout
    assert str(repo_root / "configs/deepspeed/zero2.json") not in command.stdout

    wheel_dir = tmp_path / "wheel"
    build_env = dict(env)
    build_env.pop("PYTHONPATH")
    subprocess.run([sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(wheel_dir)],
                   cwd=copy, env=build_env, check=True, capture_output=True, text=True)
    wheel, = wheel_dir.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    assert "mcitlib/cli.py" in names
    assert not any(name.startswith("mcitlib_extra/") or ".workspaces" in name for name in names)


def test_wheel_bundles_license_texts_third_party_notices_and_attributions(
    repo_root: Path, tmp_path: Path
) -> None:
    # Ensure the unused AGPLv3-derived xformers patch and entry script are excluded from third_party/LLaVA.
    assert not (repo_root / "third_party/LLaVA/llava/train/llama_xformers_attn_monkey_patch.py").exists()
    assert not (repo_root / "third_party/LLaVA/llava/train/train_xformers.py").exists()

    copy = tmp_path / "clean-src"
    _copy_build_tree(repo_root, copy)
    wheel_dir = tmp_path / "dist"
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH" and not key.startswith("MCITLIB_")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(wheel_dir)],
        cwd=copy,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    wheel, = wheel_dir.glob("*.whl")

    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        dist_info_prefixes = {name.split("/", 1)[0] for name in names if ".dist-info/" in name}
        assert len(dist_info_prefixes) == 1
        dist_info = next(iter(dist_info_prefixes))

        metadata = archive.read(f"{dist_info}/METADATA").decode("utf-8")
        assert "License-Expression: Apache-2.0 AND MIT AND BSD-3-Clause" in metadata

        expected_dist_licenses = {
            f"{dist_info}/licenses/LICENSE": ("Apache License", "Version 2.0"),
            f"{dist_info}/licenses/THIRD_PARTY_NOTICES.md": (
                "EleutherAI",
                "HuggingFace",
                "Microsoft Corporation",
                "OpenGVLab",
                "Jinpeng Chen",
                "LAMDA-CL",
                "Dao-AILab",
                "Facebook, Inc.",
                "Apache-2.0 AND MIT AND BSD-3-Clause",
            ),
            f"{dist_info}/licenses/licenses/MICROSOFT-LORA-MIT.txt": (
                "MIT License",
                "Microsoft Corporation",
                "Permission is hereby granted, free of charge",
            ),
            f"{dist_info}/licenses/licenses/DAO-AILAB-FLASH-ATTENTION-BSD-3-CLAUSE.txt": (
                "BSD 3-Clause License",
                "Copyright (c) 2022, the respective contributors",
                "Redistribution and use in source and binary forms",
            ),
            f"{dist_info}/licenses/licenses/FACEBOOK-MMF-PYTHIA-BSD-3-CLAUSE.txt": (
                "BSD License",
                "For Pythia software",
                "Copyright (c) Facebook, Inc. and its affiliates.",
                "Redistribution and use in source and binary forms",
            ),
            f"{dist_info}/licenses/docs/SAME-UPSTREAM-LICENSE.txt": (
                "MIT License",
                "LAMDA-CL",
                "Permission is hereby granted, free of charge",
            ),
            f"{dist_info}/licenses/mcitlib/backbones/internvl/intern_vit/LICENSE": (
                "MIT License",
                "OpenGVLab",
            ),
            f"{dist_info}/licenses/mcitlib/backbones/internvl/intern_vit/LICENSE-BSD-3-CLAUSE": (
                "BSD 3-Clause License",
                "Copyright (c) 2022, the respective contributors",
                "Redistribution and use in source and binary forms",
            ),
            f"{dist_info}/licenses/mcitlib/methods/_sefe/LICENSE": (
                "MIT License",
                "Jinpeng Chen",
            ),
            f"{dist_info}/licenses/mcitlib/methods/_sefe/NOTICE": (
                "EleutherAI",
                "HuggingFace",
                "Jinpeng Chen",
                "Haotian Liu",
            ),
            f"{dist_info}/licenses/mcitlib/methods/_sefe/eval_runners/LICENSE": (
                "MIT License",
                "Jinpeng Chen",
            ),
            f"{dist_info}/licenses/mcitlib/methods/_same/LICENSE": (
                "MIT License",
                "LAMDA-CL",
            ),
            f"{dist_info}/licenses/mcitlib/backbones/llava/snapshots/dcda07fb/LICENSE": (
                "Apache License",
                "Version 2.0",
            ),
            f"{dist_info}/licenses/mcitlib/backbones/llava/snapshots/dcda07fb/NOTICE": (
                "EleutherAI",
                "HuggingFace",
                "v4.37.2",
                "Haotian Liu",
            ),
            f"{dist_info}/licenses/mcitlib/backbones/llava/eval_runners/coin/LICENSE": (
                "Apache License",
                "Version 2.0",
            ),
            f"{dist_info}/licenses/mcitlib/methods/_mrlora/router_results/LICENSE": (
                "Apache License",
                "Version 2.0",
            ),
        }
        for method_dir in ("_clmoe", "_disco", "_hide", "_moelora", "_mrlora", "_smolora"):
            expected_dist_licenses[f"{dist_info}/licenses/mcitlib/methods/{method_dir}/eval_runners/LICENSE"] = (
                "Apache License",
                "Version 2.0",
            )

        for member, tokens in expected_dist_licenses.items():
            assert member in names, f"missing wheel dist-info license/notice file: {member}"
            content = archive.read(member).decode("utf-8")
            for token in tokens:
                assert token in content, f"{member} missing expected text {token!r}"

        expected_pkg_files = [
            "mcitlib/backbones/internvl/intern_vit/LICENSE",
            "mcitlib/backbones/internvl/intern_vit/LICENSE-BSD-3-CLAUSE",
            "mcitlib/backbones/llava/snapshots/dcda07fb/LICENSE",
            "mcitlib/backbones/llava/snapshots/dcda07fb/NOTICE",
            "mcitlib/backbones/llava/eval_runners/coin/LICENSE",
            "mcitlib/methods/_same/LICENSE",
            "mcitlib/methods/_sefe/LICENSE",
            "mcitlib/methods/_sefe/NOTICE",
            "mcitlib/methods/_sefe/eval_runners/LICENSE",
            "mcitlib/methods/_clmoe/eval_runners/LICENSE",
            "mcitlib/methods/_disco/eval_runners/LICENSE",
            "mcitlib/methods/_hide/eval_runners/LICENSE",
            "mcitlib/methods/_moelora/eval_runners/LICENSE",
            "mcitlib/methods/_mrlora/eval_runners/LICENSE",
            "mcitlib/methods/_mrlora/router_results/LICENSE",
            "mcitlib/methods/_smolora/eval_runners/LICENSE",
        ]
        for member in expected_pkg_files:
            assert member in names, f"missing in-package license/notice file: {member}"

        # Verify Transformers v4.37.2 upstream attribution headers are preserved inside the wheel.
        for llama_member, extra_holder in (
            ("mcitlib/backbones/llava/snapshots/dcda07fb/language_model/modeling_llama.py", None),
            ("mcitlib/methods/_sefe/llava_overrides/language_model/modeling_llama.py", "Jinpeng Chen"),
        ):
            assert llama_member in names
            header = "\n".join(archive.read(llama_member).decode("utf-8").splitlines()[:35])
            assert "EleutherAI" in header and "HuggingFace" in header
            assert "Apache License, Version 2.0" in header
            assert "MCITlib authors" in header
            if extra_holder is not None:
                assert extra_holder in header

        # Verify InternViT flash_attention.py preserves Dao-AILab v0.2.8 BSD-3-Clause attribution.
        fa_member = "mcitlib/backbones/internvl/intern_vit/flash_attention.py"
        assert fa_member in names
        fa_header = "\n".join(archive.read(fa_member).decode("utf-8").splitlines()[:15])
        assert "Dao-AILab/flash-attention" in fa_header and "v0.2.8" in fa_header
        assert "BSD 3-Clause" in fa_header and "BSD-3-Clause AND MIT" in fa_header
        assert "OpenGVLab" in fa_header

    # Verify the wheel works when unpacked into a clean site directory without the source repo on sys.path.
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(unpacked)
    run_env = dict(env)
    run_env["PYTHONPATH"] = str(unpacked)
    cli_run = subprocess.run(
        [sys.executable, "-m", "mcitlib.cli", "list"],
        cwd=tmp_path,
        env=run_env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "lora_ft" in cli_run.stdout and "sefe" in cli_run.stdout and "same" in cli_run.stdout

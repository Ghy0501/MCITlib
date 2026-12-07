# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Zero-dependency OpenAI-compatible judge configuration and endpoint helpers."""
from __future__ import annotations

import os
import urllib.parse
from collections.abc import Mapping
from typing import Any

APIBASES = {
    "OFFICIAL": "https://api.openai.com/v1/chat/completions",
}

MATH_JUDGE_MODEL_MAP = {
    "gpt-4-turbo": "gpt-4-1106-preview",
    "gpt-4-0613": "gpt-4-0613",
    "gpt-4-0125": "gpt-4-0125-preview",
    "gpt-4-0409": "gpt-4-turbo-2024-04-09",
    "chatgpt-1106": "gpt-3.5-turbo-1106",
    "chatgpt-0125": "gpt-3.5-turbo-0125",
    "gpt-4o": "gpt-4o-2024-05-13",
    "gpt-4o-0806": "gpt-4o-2024-08-06",
    "gpt-4o-mini": "gpt-4o-mini-2024-07-18",
    "qwen-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen-72b": "Qwen/Qwen2.5-72B-Instruct",
    "deepseek": "deepseek-ai/DeepSeek-V2.5",
}


def sanitize_api_base(url: str) -> str:
    """Strip URL userinfo credentials and query/fragment parameters before logging or hashing."""
    if not url:
        return ""
    parts = urllib.parse.urlsplit(str(url))
    if not parts.scheme or not parts.hostname:
        return str(url).split("?", 1)[0].split("#", 1)[0]
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    netloc = f"{host}:{parts.port}" if parts.port is not None else host
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def normalize_api_base(api_base: str | None = None, *, env: Mapping[str, str] | None = None) -> str:
    """Resolve and normalize an OpenAI-compatible chat completions endpoint."""
    source = os.environ if env is None else env
    raw = api_base
    if raw is None:
        env_base = source.get("OPENAI_API_BASE", "")
        raw = env_base if env_base else "OFFICIAL"
    if raw in APIBASES:
        return APIBASES[raw]
    if isinstance(raw, str) and raw.startswith("http"):
        normalized = raw.rstrip("/")
        if normalized.endswith("/v1"):
            normalized = f"{normalized}/chat/completions"
        return normalized
    raise NotImplementedError(f"Unknown API Base: {sanitize_api_base(str(raw))}")


def resolve_math_judge_config(
    model: str = "gpt-4o-mini",
    *,
    env: Mapping[str, str] | None = None,
    api_base: str | None = None,
    key: str | None = None,
) -> dict[str, Any]:
    """Resolve and validate MLLM-ACL Math judge model, endpoint, and credential requirements."""
    source = os.environ if env is None else env
    local_llm = (source.get("LOCAL_LLM") or "").strip()
    effective_model = local_llm if local_llm else MATH_JUDGE_MODEL_MAP.get(model, model)

    explicit_base = api_base if api_base is not None else (source.get("OPENAI_API_BASE") or "").strip()
    try:
        resolved_base = normalize_api_base(explicit_base or None, env=source)
        sanitized_base = sanitize_api_base(resolved_base)
    except NotImplementedError:
        return {
            "effective_model": effective_model,
            "local_llm": bool(local_llm),
            "api_base": explicit_base,
            "sanitized_api_base": sanitize_api_base(explicit_base),
            "ready": False,
            "error": f"unsupported OPENAI_API_BASE scheme: {sanitize_api_base(explicit_base)!r}",
            "fix": "set OPENAI_API_BASE to an http(s) OpenAI-compatible chat completions URL",
        }

    vendor_env = None
    for marker, env_name in (
        ("step", "STEPAI_API_KEY"),
        ("yi-vision", "YI_API_KEY"),
        ("internvl2-pro", "LLaVA-1.52_PRO_KEY"),
        ("abab", "MiniMax_API_KEY"),
        ("moonshot", "MOONSHOT_API_KEY"),
        ("grok", "XAI_API_KEY"),
    ):
        if marker in effective_model:
            vendor_env = env_name
            break

    if vendor_env is not None:
        effective_key = key if key is not None else source.get(vendor_env, "")
        key_ok = isinstance(effective_key, str) and bool(effective_key.strip())
        key_err = f"{vendor_env} is not set for judge model {effective_model}"
        key_fix = f"export {vendor_env}=... for judge model {effective_model}"
    else:
        effective_key = key if key is not None else source.get("OPENAI_API_KEY", "")
        key_ok = isinstance(effective_key, str) and effective_key.startswith("sk-")
        key_err = "OPENAI_API_KEY (sk-...) is not set"
        key_fix = (
            "export OPENAI_API_KEY=sk-... (required even for a local OpenAI-compatible endpoint) "
            "and set OPENAI_API_BASE when using LOCAL_LLM"
        )

    if local_llm and not explicit_base:
        return {
            "effective_model": effective_model,
            "local_llm": True,
            "api_base": resolved_base,
            "sanitized_api_base": sanitized_base,
            "ready": False,
            "error": f"LOCAL_LLM={local_llm!r} is set without OPENAI_API_BASE (would otherwise target api.openai.com)",
            "fix": "export OPENAI_API_BASE=http://<host>:<port>/v1/chat/completions and OPENAI_API_KEY=sk-local",
        }

    if not key_ok:
        return {
            "effective_model": effective_model,
            "local_llm": bool(local_llm),
            "api_base": resolved_base,
            "sanitized_api_base": sanitized_base,
            "ready": False,
            "error": key_err,
            "fix": key_fix,
        }

    return {
        "effective_model": effective_model,
        "local_llm": bool(local_llm),
        "api_base": resolved_base,
        "sanitized_api_base": sanitized_base,
        "ready": True,
        "error": None,
        "fix": None,
    }

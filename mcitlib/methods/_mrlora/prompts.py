# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 MCITlib authors
"""Routing prompts preserved from MR-LoRA's three LLaVA evaluation scripts."""
from __future__ import annotations

import re

UCIT_ROUTING_PROMPT = """You are a helpful assistant router. There are six expert models, each specializing in one of the following domains: 

Your task is to select the most suitable model based on the provided visual content, user question, and model descriptions. Consider the expertise of each model carefully and select the one best equipped to handle the given question.

**Important Instructions:**  
- Respond **only** with the letter (A,B,C,D,E,F) corresponding to the most suitable model.  
- Do **not** attempt to answer the user's question directly.  

**Model Pool:**

- **A**: A classification expert on art, cartoons, deviantart, graffiti, embroidery, graphics, origami, paintings, patterns, plastic objects, plush objects, sculptures, sketches, tattoos, toys, and video game renditions of ImageNet classes.
- **B**: An academic expert who is good at interpreting scientific figures: plots, diagrams, geometric shapes, etc.
- **C**: An expert excels in describing images taken from blind people; some images are likely to be blurry and skewed.
- **D**: An expert excels in abstract diagram recognition, comprehensive visual reasoning skills, and basic common sense knowledge.
- **E**: A math expert, adept at addition/subtraction, represented partly by a textual description and partly by an image illustrating the scenario.
- **F**: An expert who is good at captioning a broad spectrum of everyday human activities. These scenes range from professional settings and recreational sports to common domestic moments and social events, capturing a comprehensive view of daily life.

Here is the user's question: """

DCL_ROUTING_PROMPT = """You are a helpful assistant router. There are five expert models, each specializing in one of the following domains: finance(stock), science, medical imaging, autonomous driving, and remote sensing,.

Your task is to select the most suitable model based on the provided visual content, user question, and model descriptions. Consider the expertise of each model carefully, and select the one best equipped to handle the given question. 

**Important Instructions:**  
- Respond **only** with the letter (A,B,C,D,E) corresponding to the most suitable model.  
- Do **not** attempt to answer the user's question directly.  

**Model Pool:**  

- **A**: A financial expert specializing in stock market analysis using candlestick charts. This model excels at trend prediction and technical indicator analysis.
- **B**: A science expert with proficiency in biology, map interpretation, physics, and chemistry.
- **C**: A medical imaging expert, primarily focused on pathology, including cell sections and natural images of medical conditions.  
- **D**: An autonomous driving expert specializing in ego-view scene understanding, including coordinate prediction and action planning and other driving-related tasks. The input image is an image concatenated by 6 camera views.
- **E**: A remote sensing expert, adept at analyzing aerial or satellite images. This model excels at object counting, presence detection, and area estimation.
Here is the user's question: """

ACL_ROUTING_PROMPT = """You are a helpful assistant router. There are four expert models, each specializing in one of the following domains: OCR, math & logic, counting, and GUI navigation.
Your task is to select the most suitable model based on the provided visual content, user question, and model descriptions. Consider the expertise of each model carefully, and select the one best equipped to handle the given question. 

**Important Instructions:**  
- Respond **only** with the letter (A,B,C,D) corresponding to the most suitable model.  
- Do **not** attempt to answer the user's question directly.  

**Model Pool:**  
- **A**: This model excels in OCR tasks, including text extraction, handwriting recognition, and document analysis.
- **B**: This model excels in counting the number of objects in the image. However, it struggles to exact text in an image.
- **C**: This model is an expert in math and logic, including solving equations, geometry, and logical reasoning. It is capable of on puzzle test figures, algebraic reasoning over functional plots, and scientific reasoning with academic paper figures.
- **D**: This model is an expert in GUI navigation, including identifying buttons, text fields, and other UI elements from screen shots. It is capable of giving coordinates of the elements in the image and conduct action on the elements.

Here is the user's question: """

PROMPT_AFTER_QUESTION = "You only need to select the suitable model and do not answer the question. JUST answer with the model's letter from the given choices directly."

ROUTING_PROMPTS = {
    "ucit": UCIT_ROUTING_PROMPT,
    "mllm_dcl": DCL_ROUTING_PROMPT,
    "mllm_acl": ACL_ROUTING_PROMPT,
}

ROUTER_LABEL_TO_TASK_ID: dict[str, dict[str, int]] = {
    "ucit": {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6},
    "mllm_dcl": {"A": 5, "B": 4, "C": 2, "D": 3, "E": 1, "F": 1},
    "mllm_acl": {"A": 1, "B": 3, "C": 2, "D": 4},
}


def build_router_user_message(benchmark: str, raw_question: str) -> str:
    """Wrap a question exactly as the corresponding v3 router script does."""
    question = (raw_question or "").strip()
    return f"{ROUTING_PROMPTS[benchmark]}{question}\n{PROMPT_AFTER_QUESTION}"


_EXACT_LETTER_RE = re.compile(r"^[\s(\[\"'`]*([A-H])[\s)\].:,;!?\"'`]*$")
_LABELED_LETTER_RE = re.compile(r"^\(?([A-H])\)?(?:\s*[:.)\-]\s*)(.*)$", re.DOTALL)
_INLINE_OPTION_RE = re.compile(r"(?:^|[\s,;/|(\-])\(?([A-H])\)?\s*[:.)](?:\s|$)")
_CONJUNCTION_OPTION_RE = re.compile(r"(?:^|\s)(?:OR|AND|VS\.?|/|\\|-)\s*\(?([A-H])\)?(?:\b|$)")


def parse_single_router_label(raw_text: str, valid_labels: set[str] | frozenset[str] | dict[str, int]) -> str | None:
    """Parse an unambiguous single router choice label (allows explanation, rejects multi-candidate replies)."""
    text = (raw_text or "").strip().upper()
    if not text:
        return None
    allowed = {str(lbl).upper() for lbl in valid_labels}

    exact = _EXACT_LETTER_RE.fullmatch(text)
    if exact:
        return exact.group(1) if exact.group(1) in allowed else None

    labeled = _LABELED_LETTER_RE.match(text)
    if not labeled:
        return None
    first = labeled.group(1)
    if first not in allowed:
        return None
    rest = labeled.group(2).strip()
    if not rest:
        return first

    # Reject if remainder is itself another valid candidate label (e.g. "A - B", "A: B")
    rest_exact = _EXACT_LETTER_RE.fullmatch(rest)
    if rest_exact and rest_exact.group(1) in allowed:
        return None

    # Reject if any subsequent line introduces another valid option (e.g. "A) movie\nB) sports")
    for line in text.splitlines()[1:]:
        stripped = line.strip()
        if not stripped:
            continue
        m_exact = _EXACT_LETTER_RE.fullmatch(stripped)
        if m_exact and m_exact.group(1) in allowed and m_exact.group(1) != first:
            return None
        m_lbl = _LABELED_LETTER_RE.match(stripped)
        if m_lbl and m_lbl.group(1) in allowed and m_lbl.group(1) != first:
            return None

    # Reject inline secondary candidate options (e.g. "A) movie, B) sports" or "A: either A or B")
    for pattern in (_INLINE_OPTION_RE, _CONJUNCTION_OPTION_RE):
        for match in pattern.finditer(rest):
            other = match.group(1)
            if other in allowed and other != first:
                return None

    return first


def select_general_expert(
    source_benchmark: str,
    raw_text: str,
    available_task_ids: list[int] | tuple[int, ...],
) -> tuple[int, str | None, str | None]:
    """Map router text to an available 1-based expert task_id with deterministic fallback."""
    if source_benchmark not in ROUTER_LABEL_TO_TASK_ID:
        raise ValueError(f"unsupported MR-LoRA source benchmark: {source_benchmark}")
    available = sorted({int(tid) for tid in available_task_ids})
    if not available:
        raise ValueError("available_task_ids must be non-empty")
    fallback_tid = available[-1]
    mapping = ROUTER_LABEL_TO_TASK_ID[source_benchmark]

    if not (raw_text or "").strip():
        return fallback_tid, None, "empty_output"

    matched_label = parse_single_router_label(raw_text, mapping)
    if matched_label is None:
        return fallback_tid, None, "unparsed_router_output"

    selected_tid = mapping[matched_label]
    if selected_tid not in available:
        return fallback_tid, matched_label, "unavailable_expert"
    return selected_tid, matched_label, None

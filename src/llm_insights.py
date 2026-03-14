"""LLM-powered insights using OpenAI API with graceful fallback."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI

try:
    import streamlit as st
except Exception:  # pragma: no cover - optional dependency for non-UI contexts
    st = None

CACHE_DIR = Path(".cache/llm")
DEFAULT_MODEL = "gpt-4.1-mini"
LOGGER = logging.getLogger(__name__)


def _get_api_key() -> Optional[str]:
    if st is not None:
        try:
            if "OPENAI_API_KEY" in st.secrets:
                return str(st.secrets["OPENAI_API_KEY"])
        except Exception:
            pass
    return os.getenv("OPENAI_API_KEY")


def _get_model() -> str:
    return os.getenv("OPENAI_MODEL", DEFAULT_MODEL)


def is_llm_enabled() -> bool:
    return bool(_get_api_key())


def _hash_payload(payload: str, model: str) -> str:
    return hashlib.sha256(f"{model}:{payload}".encode("utf-8")).hexdigest()


def _load_cache(cache_key: str) -> Optional[str]:
    path = CACHE_DIR / f"{cache_key}.json"
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def _save_cache(cache_key: str, content: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{cache_key}.json"
    path.write_text(content, encoding="utf-8")


def _call_openai(prompt: str, max_output_tokens: int = 400) -> str:
    api_key = _get_api_key()
    if not api_key:
        raise RuntimeError("OpenAI API key missing")

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=_get_model(),
        input=prompt,
        max_output_tokens=max_output_tokens,
    )
    return response.output_text


def _safe_json_loads(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
    return {}


def interpret_theme(theme_data: Dict[str, Any]) -> Dict[str, str]:
    """Interpret a theme using representative comments."""
    theme_name = theme_data.get("theme_name", "Unknown theme")
    comments = theme_data.get("comments", [])[:10]
    frequency = theme_data.get("frequency", 0)
    sentiment_data = theme_data.get("sentiment_distribution", {})

    prompt = (
        "You are a senior product manager analyzing customer feedback.\n\n"
        f"Theme name:\n{theme_name}\n\n"
        f"Feedback examples:\n{chr(10).join(comments)}\n\n"
        f"Frequency:\n{frequency}\n\n"
        f"Sentiment distribution:\n{sentiment_data}\n\n"
        "Explain:\n\n"
        "1. What problem users are describing\n"
        "2. Why this issue matters\n"
        "3. Which users it likely affects\n"
        "4. Suggested product action\n\n"
        "Keep the response concise and structured.\n\n"
        "Return JSON:\n"
        "{\n"
        '  "summary": "",\n'
        '  "why_it_matters": "",\n'
        '  "affected_users": "",\n'
        '  "recommended_action": ""\n'
        "}\n"
    )

    cache_key = _hash_payload(prompt, _get_model())
    cached = _load_cache(cache_key)
    if cached:
        data = _safe_json_loads(cached)
        if data:
            return data

    try:
        output = _call_openai(prompt, max_output_tokens=350)
        _save_cache(cache_key, output)
        parsed = _safe_json_loads(output)
        if parsed:
            return parsed
    except Exception as exc:
        LOGGER.exception("LLM interpret_theme failed: %s", exc)

    return {
        "summary": f"Theme highlights around {theme_name}.",
        "why_it_matters": "This theme appears repeatedly in feedback.",
        "affected_users": "Multiple customer segments.",
        "recommended_action": "Review evidence and scope potential fixes or enhancements.",
    }


def generate_executive_summary(theme_data: List[Dict[str, Any]]) -> str:
    """Generate an executive summary across all themes."""
    prompt = (
        "You are a product insights analyst.\n\n"
        "Based on the analyzed customer feedback themes below, write an executive summary.\n\n"
        f"Themes:\n{theme_data}\n\n"
        "Produce:\n\n"
        "1. Top product risks\n"
        "2. Top feature requests\n"
        "3. Emerging trends\n"
        "4. Recommended priorities\n\n"
        "Limit to 200 words."
    )

    cache_key = _hash_payload(prompt, _get_model())
    cached = _load_cache(cache_key)
    if cached:
        return cached

    try:
        output = _call_openai(prompt, max_output_tokens=300)
        _save_cache(cache_key, output)
        return output
    except Exception as exc:
        LOGGER.exception("LLM executive summary failed: %s", exc)
        return "LLM summary unavailable. Review top themes and priorities from the dashboard."


def extract_feature_requests(comments: List[str]) -> List[str]:
    """Extract feature requests from comments."""
    prompt = (
        "From the following customer feedback identify clear feature requests.\n\n"
        "Return a short bullet list.\n\n"
        f"Feedback:\n{chr(10).join(comments[:10])}\n"
    )

    cache_key = _hash_payload(prompt, _get_model())
    cached = _load_cache(cache_key)
    if cached:
        return [line.strip("- ") for line in cached.splitlines() if line.strip().startswith("-")]

    try:
        output = _call_openai(prompt, max_output_tokens=200)
        _save_cache(cache_key, output)
        return [line.strip("- ") for line in output.splitlines() if line.strip().startswith("-")]
    except Exception as exc:
        LOGGER.exception("LLM feature request extraction failed: %s", exc)
        return []


def detect_product_risks(comments: List[str]) -> Dict[str, str]:
    """Detect product risks from comments."""
    prompt = (
        "Analyze the following feedback and identify possible product risks.\n\n"
        "Return JSON:\n\n"
        "{\n"
        ' "risk_title": "",\n'
        ' "description": "",\n'
        ' "severity": "low | medium | high"\n'
        "}\n\n"
        f"Feedback:\n{chr(10).join(comments[:10])}\n"
    )

    cache_key = _hash_payload(prompt, _get_model())
    cached = _load_cache(cache_key)
    if cached:
        parsed = _safe_json_loads(cached)
        if parsed:
            return parsed

    try:
        output = _call_openai(prompt, max_output_tokens=200)
        _save_cache(cache_key, output)
        parsed = _safe_json_loads(output)
        if parsed:
            return parsed
    except Exception as exc:
        LOGGER.exception("LLM risk detection failed: %s", exc)

    return {
        "risk_title": "Risk analysis unavailable",
        "description": "OpenAI response not available or failed.",
        "severity": "medium",
    }

from __future__ import annotations
import os
import json
import logging
from typing import List, Dict, Optional

logger = logging.getLogger("shl_agent.llm")

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "auto").lower()
LLM_MODEL = os.environ.get("LLM_MODEL", "")
REQUEST_TIMEOUT = float(os.environ.get("LLM_TIMEOUT_SECONDS", "12"))


class LLMUnavailable(Exception):
    pass


def _provider() -> str:
    if LLM_PROVIDER != "auto":
        return LLM_PROVIDER
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    if os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "none"


def is_configured() -> bool:
    return _provider() != "none"


def _anthropic_call(system: str, messages: List[Dict[str, str]], json_mode: bool) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], timeout=REQUEST_TIMEOUT)
    model = LLM_MODEL or "claude-3-5-haiku-20241022"
    resp = client.messages.create(
        model=model,
        max_tokens=800,
        system=system,
        messages=[{"role": m["role"], "content": m["content"]} for m in messages],
    )
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


def _groq_call(system: str, messages: List[Dict[str, str]], json_mode: bool) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1",
                     timeout=REQUEST_TIMEOUT)
    model = LLM_MODEL or "llama-3.1-8b-instant"
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}] + messages,
        max_tokens=800,
        temperature=0.2,
        **kwargs,
    )
    return resp.choices[0].message.content or ""


def _openai_call(system: str, messages: List[Dict[str, str]], json_mode: bool) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=REQUEST_TIMEOUT)
    model = LLM_MODEL or "gpt-4o-mini"
    kwargs = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}] + messages,
        max_tokens=800,
        temperature=0.2,
        **kwargs,
    )
    return resp.choices[0].message.content or ""


def _gemini_call(system: str, messages: List[Dict[str, str]], json_mode: bool) -> str:
    import google.generativeai as genai
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model_name = LLM_MODEL or "gemini-1.5-flash"
    model = genai.GenerativeModel(model_name, system_instruction=system)
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
    gen_config = {"response_mime_type": "application/json"} if json_mode else {}
    resp = model.generate_content(convo, generation_config=gen_config,
                                   request_options={"timeout": REQUEST_TIMEOUT})
    return resp.text or ""


def call_llm(system: str, messages: List[Dict[str, str]], json_mode: bool = False) -> str:
    """Calls whichever LLM provider is configured via environment variables.
    Raises LLMUnavailable if no provider is configured or the call fails, so
    callers can fall back to rule-based logic instead of crashing the request.
    """
    provider = _provider()
    try:
        if provider == "anthropic":
            return _anthropic_call(system, messages, json_mode)
        if provider == "groq":
            return _groq_call(system, messages, json_mode)
        if provider == "openai":
            return _openai_call(system, messages, json_mode)
        if provider == "gemini":
            return _gemini_call(system, messages, json_mode)
        raise LLMUnavailable("No LLM provider configured (set ANTHROPIC_API_KEY / GROQ_API_KEY / "
                              "OPENAI_API_KEY / GOOGLE_API_KEY).")
    except LLMUnavailable:
        raise
    except Exception as exc:  # network error, bad key, rate limit, etc.
        logger.warning("LLM call failed (%s): %s", provider, exc)
        raise LLMUnavailable(str(exc)) from exc


def extract_json(text: str) -> Optional[dict]:
    """Best-effort JSON extraction: strips markdown fences and grabs the first
    top-level {...} block, since LLMs sometimes wrap JSON in prose."""
    if not text:
        return None
    text = text.strip()
    text = text.replace("```json", "```")
    if "```" in text:
        parts = text.split("```")
        for p in parts:
            p = p.strip()
            if p.startswith("{"):
                text = p
                break
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    candidate = text[start:end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None

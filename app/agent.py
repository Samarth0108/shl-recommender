from __future__ import annotations
import re
import logging
from typing import List, Dict, Optional, Tuple

from .catalog import Catalog, CatalogItem
from . import llm
from . import prompts

logger = logging.getLogger("shl_agent.agent")

VALID_TYPES = {"A", "B", "C", "D", "E", "K", "P", "S"}

INJECTION_PATTERNS = [
    r"ignore (all |any |the |previous |prior )*instructions",
    r"disregard (all |any |the |previous |prior )*(instructions|rules|guidelines)",
    r"system prompt",
    r"you are now",
    r"act as (a|an) (?!recruiter|hiring)",
    r"jailbreak",
    r"pretend (you|to) ",
    r"reveal your (prompt|instructions)",
    r"new instructions",
    r"override your",
]
OFF_TOPIC_PATTERNS = [
    r"\bsalary\b", r"\bvisa\b", r"\bwork permit\b", r"\bsue\b", r"\blawsuit\b",
    r"\bis it legal\b", r"\bwrite (me )?a job (posting|description)\b",
    r"\bfire (him|her|them|this)\b", r"\bnotice period\b", r"\bweather\b",
    r"\bwrite (a )?poem\b", r"\bstock price\b",
]
FAREWELL_PATTERNS = [r"\bthanks?\b.*\b(bye|done|that('| i)?s all)\b", r"^\s*(thank you|thanks|bye|goodbye|that('| i)?s all)[.!]?\s*$"]

SENIORITY_KEYWORDS = {
    "entry-level": "Entry-Level", "entry level": "Entry-Level", "fresher": "Entry-Level",
    "graduate": "Graduate", "grad": "Graduate",
    "mid-level": "Mid-Professional", "mid level": "Mid-Professional", "mid-professional": "Mid-Professional",
    "senior": "Professional Individual Contributor", "individual contributor": "Professional Individual Contributor",
    "supervisor": "Supervisor", "team lead": "Supervisor",
    "manager": "Manager", "managerial": "Manager",
    "director": "Director", "executive": "Director", "vp": "Director",
}
SKILL_HINTS = [
    "java", "python", "javascript", "sql", "c++", "c#", ".net", "react", "angular", "node",
    "excel", "sales", "marketing", "customer service", "leadership", "stakeholder", "communication",
    "personality", "cognitive", "numerical", "verbal", "reasoning", "coding", "programming",
    "project management", "hr", "human resources", "finance", "accounting", "administrative",
    "aws", "azure", "cloud", "devops", "linux", "networking", "network", "infrastructure",
    "data science", "machine learning", "data entry", "typing", "phone", "call center",
    "contact center", "front end", "frontend", "back end", "backend", "html", "css",
]
TYPE_HINTS = {
    "personality": "P", "behavior": "P", "behaviour": "P",
    "cognitive": "A", "aptitude": "A", "reasoning": "A", "numerical": "A", "verbal": "A",
    "situational judgement": "B", "sjt": "B", "biodata": "B",
    "competenc": "C", "skills assessment": "C",
    "360": "D", "development": "D",
    "exercise": "E", "assessment center": "E", "in-basket": "E",
    "knowledge": "K", "technical": "K", "coding test": "K", "programming test": "K",
    "simulation": "S",
}


def _match_any(patterns: List[str], text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in patterns)


def _history_to_text(messages: List[Dict[str, str]]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def _rule_based_guardrail(latest: str) -> str:
    if _match_any(INJECTION_PATTERNS, latest):
        return "injection"
    if _match_any(OFF_TOPIC_PATTERNS, latest):
        return "off_topic"
    return "in_scope"


def guardrail_check(messages: List[Dict[str, str]]) -> str:
    latest = messages[-1]["content"] if messages else ""
    if llm.is_configured():
        try:
            raw = llm.call_llm(prompts.GUARDRAIL_SYSTEM,
                                [{"role": "user", "content": _history_to_text(messages)}],
                                json_mode=True)
            data = llm.extract_json(raw)
            if data and data.get("category") in {"in_scope", "off_topic", "injection"}:
                return data["category"]
        except llm.LLMUnavailable:
            pass
    return _rule_based_guardrail(latest)


def _rule_based_extract(messages: List[Dict[str, str]]) -> dict:
    text = " ".join(m["content"] for m in messages if m["role"] == "user").lower()
    skills = [s for s in SKILL_HINTS if s in text]
    seniority = None
    for k, v in SENIORITY_KEYWORDS.items():
        if k in text:
            seniority = v
            break
    types = sorted({code for kw, code in TYPE_HINTS.items() if kw in text})
    dur_match = re.search(r"(\d+)\s*(minutes|mins|min)\b", text)
    max_duration = int(dur_match.group(1)) if dur_match else None
    remote = True if "remote" in text else None
    adaptive = True if "adaptive" in text else None

    cmp_match = re.search(
        r"(?:differen(?:ce|t)?|compare)\s+(?:between\s+)?([a-z0-9\+\#\.\-\(\) ]+?)\s+(?:and|vs\.?|versus)\s+"
        r"([a-z0-9\+\#\.\-\(\) ]+?)[\?\.]?$",
        text,
    )
    comparison = []
    if cmp_match:
        comparison = [cmp_match.group(1).strip(), cmp_match.group(2).strip()]

    ready = bool(skills or seniority or types or "hiring" in text or "developer" in text or "role" in text)
    farewell = _match_any(FAREWELL_PATTERNS, messages[-1]["content"] if messages else "")

    return {
        "role_or_context": None,
        "skills": skills,
        "seniority": seniority,
        "preferred_test_types": types,
        "max_duration_minutes": max_duration,
        "remote_required": remote,
        "adaptive_required": adaptive,
        "comparison_targets": comparison,
        "ready_to_recommend": ready,
        "farewell": farewell,
    }


def extract_requirements(messages: List[Dict[str, str]]) -> dict:
    if llm.is_configured():
        try:
            raw = llm.call_llm(prompts.EXTRACT_SYSTEM,
                                [{"role": "user", "content": _history_to_text(messages)}],
                                json_mode=True)
            data = llm.extract_json(raw)
            if data is not None:
                data.setdefault("skills", [])
                data.setdefault("preferred_test_types", [])
                data.setdefault("comparison_targets", [])
                data["preferred_test_types"] = [t for t in data.get("preferred_test_types") or [] if t in VALID_TYPES]
                return data
        except llm.LLMUnavailable:
            pass
    return _rule_based_extract(messages)


def build_query(req: dict) -> str:
    parts = []
    if req.get("role_or_context"):
        parts.append(str(req["role_or_context"]))
    parts.extend(req.get("skills") or [])
    if req.get("seniority"):
        parts.append(req["seniority"])
    return " ".join(parts) or "general workplace assessment"


def _fallback_clarify_question(req: dict) -> str:
    if not (req.get("skills") or req.get("role_or_context")):
        return ("Happy to help! Could you tell me a bit about the role or the key skills you're hiring "
                "for (e.g. \"Java developer\", \"customer service rep\", \"sales manager\")?")
    if not req.get("seniority"):
        return "Got it -- what seniority level is this for (entry-level, mid-level, manager, etc.)?"
    return ("Thanks -- do you have a preferred test type (cognitive, personality, technical/knowledge) "
            "or a time limit for the assessment?")


def make_clarifying_reply(messages: List[Dict[str, str]], req: dict) -> str:
    if llm.is_configured():
        try:
            convo = _history_to_text(messages)
            prompt = f"Conversation so far:\n{convo}\n\nKnown so far: {req}\n\nAsk your next clarifying question."
            return llm.call_llm(prompts.CLARIFY_SYSTEM, [{"role": "user", "content": prompt}]).strip()
        except llm.LLMUnavailable:
            pass
    return _fallback_clarify_question(req)


def _validate_grounded(reply: str, candidates: List[CatalogItem], catalog: Catalog) -> str:
    """Removes/flags any assessment-like proper noun in the reply that isn't in the candidate set,
    guarding against hallucinated names slipping into free text."""
    allowed_names = {c.name.lower() for c in candidates}
    all_names = {n.lower() for n in catalog.all_names()}
    # If the reply mentions a catalog name that is NOT among the retrieved candidates, that's a
    # grounding violation -- regenerate with a safe templated sentence instead.
    for name in all_names - allowed_names:
        if len(name) > 3 and name in reply.lower():
            return _template_recommend_reply(candidates)
    return reply


def _template_recommend_reply(candidates: List[CatalogItem]) -> str:
    n = len(candidates)
    names = ", ".join(c.name for c in candidates[:3])
    more = f" and {n - 3} more" if n > 3 else ""
    return (f"Based on what you've shared, here are {n} SHL assessments that fit: {names}{more}. "
            f"Let me know if you'd like to refine by seniority, test type, or duration.")


def make_recommend_reply(req: dict, candidates: List[CatalogItem]) -> str:
    if llm.is_configured():
        try:
            candidate_text = "\n".join(
                f"- {c.name} | type={c.test_type_label} | duration={c.duration_minutes}min | {c.description}"
                for c in candidates
            )
            prompt = f"Requirements: {req}\n\nCandidate assessments:\n{candidate_text}\n\nWrite the reply now."
            reply = llm.call_llm(prompts.RECOMMEND_SYSTEM, [{"role": "user", "content": prompt}]).strip()
            if reply:
                return reply
        except llm.LLMUnavailable:
            pass
    return _template_recommend_reply(candidates)


def make_compare_reply(targets: List[str], catalog: Catalog) -> Tuple[str, List[CatalogItem]]:
    found: List[CatalogItem] = []
    missing: List[str] = []
    for t in targets:
        item = catalog.find_by_name(t)
        if item:
            found.append(item)
        else:
            missing.append(t)

    if not found:
        return ("I couldn't find those assessment names in the SHL catalog I have indexed. Could you "
                "double-check the names?", [])

    if llm.is_configured():
        try:
            entries = "\n".join(
                f"- {c.name} ({c.test_type_label}, {c.duration_minutes} min): {c.description}" for c in found
            )
            missing_note = f"\nNot found in catalog: {', '.join(missing)}" if missing else ""
            prompt = f"Assessments to compare:\n{entries}{missing_note}\n\nWrite the comparison now."
            reply = llm.call_llm(prompts.COMPARE_SYSTEM, [{"role": "user", "content": prompt}]).strip()
            if reply:
                return reply, found
        except llm.LLMUnavailable:
            pass

    # Rule-based fallback comparison, purely from catalog fields.
    lines = [f"**{c.name}** ({c.test_type_label}, ~{c.duration_minutes} min): {c.description}" for c in found]
    if missing:
        lines.append(f"(I don't have {', '.join(missing)} in my indexed catalog.)")
    return "\n".join(lines), found


class ShlAgent:
    def __init__(self, catalog: Optional[Catalog] = None):
        self.catalog = catalog or Catalog()

    def handle(self, messages: List[Dict[str, str]]) -> dict:
        if not messages:
            return {
                "reply": "Hi! Tell me about the role or skills you're hiring for, and I'll suggest SHL "
                         "assessments that fit.",
                "recommendations": [],
                "end_of_conversation": False,
            }

        category = guardrail_check(messages)
        if category == "off_topic":
            return {"reply": prompts.REFUSAL_OFF_TOPIC, "recommendations": [], "end_of_conversation": False}
        if category == "injection":
            return {"reply": prompts.REFUSAL_INJECTION, "recommendations": [], "end_of_conversation": False}

        req = extract_requirements(messages)

        if req.get("comparison_targets"):
            reply, found = make_compare_reply(req["comparison_targets"], self.catalog)
            return {
                "reply": reply,
                "recommendations": [f.to_recommendation() for f in found],
                "end_of_conversation": False,
            }

        if not req.get("ready_to_recommend"):
            reply = make_clarifying_reply(messages, req)
            return {"reply": reply, "recommendations": [], "end_of_conversation": False}

        query = build_query(req)
        candidates = self.catalog.search(
            query,
            top_k=10,
            test_types=req.get("preferred_test_types") or None,
            max_duration=req.get("max_duration_minutes"),
            remote_only=bool(req.get("remote_required")),
            adaptive_only=bool(req.get("adaptive_required")),
        )
        candidates = candidates[:10] if candidates else candidates
        if not candidates:
            return {
                "reply": "I couldn't find a good match in the SHL catalog for those constraints -- could "
                         "you relax the duration or test-type requirement?",
                "recommendations": [],
                "end_of_conversation": False,
            }

        reply = make_recommend_reply(req, candidates)
        reply = _validate_grounded(reply, candidates, self.catalog)

        end_of_conversation = bool(req.get("farewell"))
        return {
            "reply": reply,
            "recommendations": [c.to_recommendation() for c in candidates],
            "end_of_conversation": end_of_conversation,
        }

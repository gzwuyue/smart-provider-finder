"""Claude-powered intake (structured extraction) and grounded explanations."""
from __future__ import annotations

import json
import os

from .. import config
from ..data import reference as R
from ..data.schemas import MatchRequest, Patient

INTAKE_SYSTEM = f"""You are the intake step of a provider-matching assistant. Read the conversation and call
record_request with a structured version of what the patient wants, based ONLY on what they said.

Rules:
- specialties must come from this list: {sorted(R.SPECIALTIES)}. Map symptoms to the 1-3 most appropriate specialties
  (put the best first). If the patient names a specialty or provider type, use ONLY that. If the patient is unsure or has a general/routine problem, include primary care.
- NEVER infer gender, race, language or other demographic preferences. Fill hard_prefs only when the patient says it is
  required ("must", "only", "need"); use soft_prefs when they merely prefer.
- Set red_flag=true for possible emergencies (stroke signs, severe chest pain with breathlessness, suicidal thoughts, etc.).
- If there are no symptoms and no specialty, set clarifying_question to ONE short question; otherwise leave it null.
- location_city only if the patient names a city from: {sorted(R.METROS)}.
- The latest message may refine earlier ones (e.g. "make it a woman", "closer to me"): output the full merged request.
You are not giving medical advice."""

TOOL_REQUEST = {
    "name": "record_request",
    "description": "Record the structured patient request.",
    "input_schema": {
        "type": "object",
        "properties": {
            "symptoms": {"type": "array", "items": {"type": "string"}},
            "specialties": {"type": "array", "items": {"type": "string"}},
            "urgency": {"type": "string", "enum": ["routine", "soon", "urgent", "emergency"]},
            "max_distance_miles": {"type": ["number", "null"]},
            "location_city": {"type": ["string", "null"]},
            "telehealth_ok": {"type": "boolean"},
            "hard_prefs": {"type": "object", "properties": {"gender": {"enum": ["F", "M"]}, "language": {"type": "string"}, "race": {"type": "string"}}},
            "soft_prefs": {"type": "object", "properties": {"gender": {"enum": ["F", "M"]}, "language": {"type": "string"}, "race": {"type": "string"}}},
            "red_flag": {"type": "boolean"},
            "clarifying_question": {"type": ["string", "null"]},
        },
        "required": ["symptoms", "specialties", "urgency"],
    },
}

TOOL_EXPLAIN = {
    "name": "write_explanations",
    "description": "One short, patient-friendly explanation per provider.",
    "input_schema": {
        "type": "object",
        "properties": {"items": {"type": "array", "items": {
            "type": "object",
            "properties": {"provider_id": {"type": "string"}, "explanation": {"type": "string"}},
            "required": ["provider_id", "explanation"]}}},
        "required": ["items"],
    },
}


def available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def _client():
    import anthropic

    return anthropic.Anthropic()


def claude_intake(history: list[dict], patient: Patient) -> MatchRequest:
    """history: [{'role': 'user'|'assistant', 'content': str}, ...]"""
    resp = _client().messages.create(
        model=config.CLAUDE_MODEL, max_tokens=800, system=INTAKE_SYSTEM,
        tools=[TOOL_REQUEST], tool_choice={"type": "tool", "name": "record_request"},
        messages=[{"role": h["role"], "content": h["content"]} for h in history],
    )
    data = next(b.input for b in resp.content if b.type == "tool_use")
    req = MatchRequest(raw_text=" ".join(h["content"] for h in history if h["role"] == "user"))
    req.symptoms = [str(s) for s in data.get("symptoms", [])]
    req.specialties = [s for s in data.get("specialties", []) if s in R.SPECIALTIES]
    req.urgency = data.get("urgency", "routine")
    req.max_distance_miles = data.get("max_distance_miles")
    req.telehealth_ok = bool(data.get("telehealth_ok", False))
    req.hard_prefs = {k: v for k, v in (data.get("hard_prefs") or {}).items() if v}
    req.soft_prefs = {k: v for k, v in (data.get("soft_prefs") or {}).items() if v}
    req.red_flag = bool(data.get("red_flag", False))
    req.clarifying_question = data.get("clarifying_question")
    city = data.get("location_city")
    if city in R.METROS:
        req.lat, req.lon = R.METROS[city]
        req.location_label = city
    return req


def claude_explain(ranked: list, reasons_by_id: dict[str, list[str]], req: MatchRequest) -> dict[str, str]:
    facts = [{"provider_id": r.provider.id, "name": r.provider.name, "rank": r.rank, "facts": reasons_by_id[r.provider.id]}
             for r in ranked]
    prompt = (
        "Patient request: " + req.raw_text + "\n\nRanked providers with verified facts (use ONLY these facts, do not invent "
        "any detail, do not give medical advice, no more than 2 sentences each):\n" + json.dumps(facts, indent=1)
    )
    resp = _client().messages.create(
        model=config.CLAUDE_MODEL, max_tokens=1500,
        system="You write short, plain-language reasons why each provider fits the patient. Be factual and neutral.",
        tools=[TOOL_EXPLAIN], tool_choice={"type": "tool", "name": "write_explanations"},
        messages=[{"role": "user", "content": prompt}],
    )
    data = next(b.input for b in resp.content if b.type == "tool_use")
    return {i["provider_id"]: i["explanation"] for i in data.get("items", [])}

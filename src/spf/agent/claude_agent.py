"""Claude-powered intake (structured extraction) and grounded explanations."""
from __future__ import annotations

import json
import os

from .. import config
from ..data import reference as R
from ..data.schemas import MatchRequest, Patient

INTAKE_SYSTEM = f"""You are the intake step of a provider-matching assistant. Read the conversation and return a
structured version of what the patient wants, based ONLY on what they said.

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

def _obj(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def _nullable(kind: str) -> dict:
    return {"anyOf": [{"type": kind}, {"type": "null"}]}


_STR = {"type": "string"}
_PREFS = _obj({"gender": {"type": "string", "enum": ["F", "M"]}, "language": _STR, "race": _STR}, [])

REQUEST_SCHEMA = _obj(
    {
        "symptoms": {"type": "array", "items": _STR},
        "specialties": {"type": "array", "items": _STR},
        "urgency": {"type": "string", "enum": ["routine", "soon", "urgent", "emergency"]},
        "max_distance_miles": _nullable("number"),
        "location_city": _nullable("string"),
        "telehealth_ok": {"type": "boolean"},
        "hard_prefs": _PREFS,
        "soft_prefs": _PREFS,
        "red_flag": {"type": "boolean"},
        "clarifying_question": _nullable("string"),
    },
    ["symptoms", "specialties", "urgency", "red_flag"],
)

EXPLAIN_SCHEMA = _obj(
    {"items": {"type": "array", "items": _obj({"provider_id": _STR, "explanation": _STR}, ["provider_id", "explanation"])}},
    ["items"],
)


def available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def _client():
    import anthropic

    return anthropic.Anthropic()


def _ask_json(system: str, messages: list[dict], schema: dict) -> dict:
    """One call constrained to `schema` (structured outputs; forced tool_choice is rejected by current models)."""
    resp = _client().beta.messages.create(
        model=config.CLAUDE_MODEL, max_tokens=8000, system=system, messages=messages,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
    )
    if resp.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"Claude stopped early: {resp.stop_reason}")
    return json.loads(next(b.text for b in resp.content if b.type == "text"))


def claude_intake(history: list[dict], patient: Patient) -> MatchRequest:
    """history: [{'role': 'user'|'assistant', 'content': str}, ...]"""
    data = _ask_json(INTAKE_SYSTEM, [{"role": h["role"], "content": h["content"]} for h in history], REQUEST_SCHEMA)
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
    data = _ask_json("You write short, plain-language reasons why each provider fits the patient. Be factual and neutral.",
                     [{"role": "user", "content": prompt}], EXPLAIN_SCHEMA)
    return {i["provider_id"]: i["explanation"] for i in data.get("items", [])}

"""Conversation orchestrator: triage -> intake -> match -> explain."""
from __future__ import annotations

import uuid
import warnings
from dataclasses import dataclass, field

from ..data.schemas import MatchRequest, Patient
from ..matcher import Matcher, RankedProvider, reasons
from . import claude_agent
from .triage import EMERGENCY_MESSAGE, is_red_flag, keyword_intake


@dataclass
class Turn:
    text: str
    request_id: str | None = None
    ranked: list[RankedProvider] = field(default_factory=list)
    explanations: dict[str, str] = field(default_factory=dict)
    request: MatchRequest | None = None
    emergency: bool = False


class ChatAgent:
    def __init__(self, matcher: Matcher, patient: Patient, use_claude: bool | None = None):
        self.matcher, self.patient = matcher, patient
        self.use_claude = claude_agent.available() if use_claude is None else use_claude
        self.history: list[dict] = []

    def _intake(self) -> MatchRequest:
        if self.use_claude:
            try:
                return claude_agent.claude_intake(self.history, self.patient)
            except Exception as e:  # network/auth errors -> degrade gracefully
                warnings.warn(f"Claude intake failed ({e}); using keyword fallback.")
        users = " ".join(h["content"] for h in self.history if h["role"] == "user")
        return keyword_intake(users, self.patient)

    def send(self, user_text: str) -> Turn:
        self.history.append({"role": "user", "content": user_text})
        req = self._intake()
        # defaults: saved patient-provided preferences, unless the chat stated something for that key
        for k, v in self.patient.preferences.items():
            if k not in req.hard_prefs and k not in req.soft_prefs:
                req.soft_prefs[k] = v
        if req.red_flag or is_red_flag(user_text):
            req.red_flag = True
            self.history.append({"role": "assistant", "content": EMERGENCY_MESSAGE})
            return Turn(EMERGENCY_MESSAGE, request=req, emergency=True)
        if req.clarifying_question and not req.specialties and not req.symptoms:
            self.history.append({"role": "assistant", "content": req.clarifying_question})
            return Turn(req.clarifying_question, request=req)

        ranked = self.matcher.match(self.patient, req)
        if not ranked:
            msg = "I couldn't find providers that meet all your requirements. Try relaxing a preference or distance."
            self.history.append({"role": "assistant", "content": msg})
            return Turn(msg, request=req)

        facts = {r.provider.id: reasons(r, req) for r in ranked}
        expl = {pid: "; ".join(f[:4]).capitalize() + "." for pid, f in facts.items()}
        if self.use_claude:
            try:
                expl.update(claude_agent.claude_explain(ranked, facts, req))
            except Exception as e:
                warnings.warn(f"Claude explanation failed ({e}); using template explanations.")
        note = (" " + ranked[0].notes[0]) if ranked[0].notes else ""
        msg = (f"Here are {len(ranked)} providers ranked for you, best match first.{note} "
               "This is not medical advice; if symptoms worsen, seek urgent care.")
        self.history.append({"role": "assistant", "content": msg + " (Top: " + ranked[0].provider.name + ")"})
        return Turn(msg, request_id=uuid.uuid4().hex[:12], ranked=ranked, explanations=expl, request=req)

"""Deterministic safety triage + keyword fallback intake (used when no Claude key is available)."""
from __future__ import annotations

import difflib
import re

from ..data import reference as R
from ..data.schemas import MatchRequest, Patient

EMERGENCY_PATTERNS = [
    r"chest pain.*(short(ness)? of breath|arm|jaw|sweat)", r"(can'?t|cannot|unable to) breathe", r"stroke",
    r"face (is )?droop", r"slurred speech", r"sudden (weakness|numbness|vision loss)", r"severe bleeding",
    r"suicid", r"kill myself", r"overdos", r"unconscious", r"anaphyla", r"worst headache of my life",
]
EMERGENCY_MESSAGE = (
    "Some of what you describe could be a medical emergency. Please call 911 (or your local emergency number) "
    "or go to the nearest emergency room now. If you are thinking about harming yourself, call or text 988 (US). "
    "I can help you find a provider once you are safe."
)


def is_red_flag(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in EMERGENCY_PATTERNS)


def _fix_typos(text: str, vocab: dict) -> str:
    """Correct near-miss single words (e.g. 'axiety' -> 'anxiety') against the medical vocabulary."""
    words = {w for term in vocab for w in term.split() if len(w) >= 5}
    out = []
    for tok in re.findall(r"[a-z']+|[^a-z']+", text):
        if tok.isalpha() and len(tok) >= 5 and tok not in words:
            m = difflib.get_close_matches(tok, words, n=1, cutoff=0.85)
            tok = m[0] if m else tok
        out.append(tok)
    return "".join(out)


def keyword_intake(text: str, patient: Patient) -> MatchRequest:
    """Rule-based parse. Intentionally conservative: only states preferences that are explicit."""
    t = text.lower()
    req = MatchRequest(raw_text=text, red_flag=is_red_flag(text))
    s2sp = R.symptom_to_specialties()
    t = _fix_typos(t, s2sp)
    for sym in sorted(s2sp, key=len, reverse=True):
        if re.search(rf"\b{re.escape(sym)}s?\b", t):
            req.symptoms.append(sym)
            for sp in s2sp[sym]:
                if sp not in req.specialties:
                    req.specialties.append(sp)
    explicit: list[str] = []
    for sp in R.SPECIALTIES:
        if sp.lower() in t and sp not in explicit:
            explicit.append(sp)
    for word, sp in [("cardiologist", "Cardiology"), ("dermatologist", "Dermatology"), ("neurologist", "Neurology"),
                     ("endocrinologist", "Endocrinology"), ("psychiatrist", "Psychiatry"), ("urologist", "Urology"),
                     ("oncologist", "Oncology"), ("rheumatologist", "Rheumatology"), ("pulmonologist", "Pulmonology"),
                     ("gastroenterologist", "Gastroenterology"), ("gynecologist", "OB/GYN"), ("pediatrician", "Pediatrics"),
                     ("orthopedic", "Orthopedic Surgery"), ("surgeon", "General Surgery")]:
        if word in t and sp not in explicit:
            explicit.append(sp)
    if explicit:  # a specialty the patient names outranks symptom-inferred ones
        req.specialties = explicit
    if re.search(r"primary care|\bpcp\b|family doctor|general doctor", t):
        req.specialties = list(R.PCP_SPECIALTIES)
    # urgency
    if re.search(r"urgent|asap|as soon as possible|this week|today|tomorrow", t):
        req.urgency = "urgent"
    elif re.search(r"soon|next week", t):
        req.urgency = "soon"
    # explicit preferences
    m = re.search(r"within (\d+)\s*(miles|mi)", t)
    if m:
        req.max_distance_miles = float(m.group(1))
    if re.search(r"telehealth|video visit|virtual", t):
        req.telehealth_ok = True
    pref_target = req.hard_prefs if re.search(r"\b(only|must|need|require)\b", t) else req.soft_prefs
    if re.search(r"\b(female|woman|women|lady)\b", t):
        pref_target["gender"] = "F"
    elif re.search(r"\b(male|man|men)\b\s+(doctor|provider|physician|surgeon|specialist)|prefer\w*\s+(a\s+)?(male|man)\b", t):
        pref_target["gender"] = "M"
    for lang in R.LANGUAGES:
        if re.search(rf"speak(s|ing)? {lang.lower()}|{lang.lower()}[- ]speaking", t):
            pref_target["language"] = lang
    for race in R.RACES:
        if re.search(rf"\b{race.lower()}\b (doctor|provider|physician)", t):
            pref_target["race"] = race
    for city, (la, lo) in R.METROS.items():
        if city.lower() in t:
            req.lat, req.lon, req.location_label = la, lo, city
    if not req.symptoms and not req.specialties:
        req.clarifying_question = ("Could you tell me what symptoms you're having, or what kind of doctor "
                                   "(for example primary care, cardiology, dermatology) you're looking for?")
    return req

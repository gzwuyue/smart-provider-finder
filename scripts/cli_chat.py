"""Terminal chat for quick manual checks. Usage: python scripts/cli_chat.py [PATIENT_ID]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spf.agent.chat import ChatAgent  # noqa: E402
from spf.runtime import load_matcher  # noqa: E402

matcher, patients = load_matcher()
pid = sys.argv[1] if len(sys.argv) > 1 else patients[0].id
patient = next(p for p in patients if p.id == pid)
agent = ChatAgent(matcher, patient)
print(f"[{patient.id}] {patient.name}, {patient.age}{patient.sex}, {patient.metro}, {patient.insurance}; "
      f"conditions: {', '.join(c['name'] for c in patient.conditions) or 'none'}; ranker={matcher.ranker.name}; "
      f"claude={'on' if agent.use_claude else 'off (keyword fallback)'}")
while True:
    try:
        text = input("\nyou> ").strip()
    except EOFError:
        break
    if not text:
        break
    turn = agent.send(text)
    print("\n" + turn.text)
    for r in turn.ranked:
        p = r.provider
        print(f"{r.rank:>2}. {p.name} | {p.specialty}{' / ' + p.subspecialty if p.subspecialty else ''} | "
              f"{r.features['distance_miles']:.1f} mi | wait {int(r.features['wait_days'])}d | score {r.score:.2f}")
        print(f"    {turn.explanations[p.id]}")

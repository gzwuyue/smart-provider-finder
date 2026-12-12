import numpy as np
import pytest

from spf.agent.chat import ChatAgent
from spf.agent.triage import is_red_flag, keyword_intake
from spf.data.schemas import MatchRequest
from spf.eval.metrics import ndcg_at_k
from spf.features.builder import FEATURES, specialty_fit
from spf.feedback.simulator import grade, sample_request, true_utility
from spf.retrieval.geo import haversine_miles
from spf.retrieval.filters import distances


def test_haversine_known_distance():
    # Chicago -> Boston is about 850 miles
    d = haversine_miles(41.88, -87.63, 42.36, -71.06)
    assert 840 < float(d) < 870
    assert float(haversine_miles(10, 10, 10, 10)) == pytest.approx(0.0, abs=1e-6)


def test_hard_constraints_never_violated(world):
    matcher, providers, patients = world
    rng = np.random.default_rng(0)
    checked = 0
    for p in patients[:40]:
        req = sample_request(rng, p)
        req.hard_prefs = {"gender": "F"}
        req.specialties = ["Family Medicine", "Internal Medicine"]
        out = matcher.match(p, req)
        dist = distances(matcher.providers, p, req)
        for rp in out:
            pr = rp.provider
            assert pr.gender == "F"
            assert pr.specialty in req.specialties
            assert p.insurance in pr.insurances
            assert pr.accepting_new or pr.id == p.pcp_id
            i = matcher.providers.index(pr)
            widened = bool(rp.notes)
            limit = (req.max_distance_miles or 25) * (2 if widened else 1)
            assert dist[i] <= limit or (req.telehealth_ok and pr.telehealth)
            checked += 1
    assert checked > 0


def test_features_shape_and_ranking_sorted(world):
    matcher, _, patients = world
    req = MatchRequest(symptoms=["knee pain"], specialties=["Orthopedic Surgery"], max_distance_miles=60)
    out = matcher.match(patients[0], req)
    assert all(set(r.features) == set(FEATURES) for r in out)
    scores = [r.score for r in out]
    assert scores == sorted(scores, reverse=True)
    assert [r.rank for r in out] == list(range(1, len(out) + 1))


def test_first_choice_specialty_counts_more(world):
    assert specialty_fit("Rheumatology", ["Rheumatology", "Family Medicine"]) == 1.0
    assert 0 < specialty_fit("Family Medicine", ["Rheumatology", "Family Medicine"]) < 1.0
    assert specialty_fit("Internal Medicine", ["Family Medicine", "Internal Medicine"]) == 1.0
    assert specialty_fit("Urology", ["Rheumatology"]) == 0.0


def test_preferences_only_when_stated(world):
    matcher, _, patients = world
    req = MatchRequest(symptoms=["knee pain"], specialties=["Orthopedic Surgery"], max_distance_miles=60)
    for r in matcher.match(patients[1], req):
        assert r.features["pref_gender"] == r.features["pref_language"] == r.features["pref_race"] == 0.0


def test_red_flag_triage_and_chat_emergency(world):
    matcher, _, patients = world
    assert is_red_flag("I have chest pain and shortness of breath")
    assert not is_red_flag("my knee hurts")
    turn = ChatAgent(matcher, patients[0], use_claude=False).send("I have chest pain and shortness of breath")
    assert turn.emergency and not turn.ranked and "911" in turn.text


def test_emergency_does_not_stick_to_next_message(world):
    matcher, _, patients = world
    agent = ChatAgent(matcher, patients[0], use_claude=False)
    assert agent.send("I have chest pain and shortness of breath").emergency
    turn = agent.send("I am having migraine")
    assert not turn.emergency and turn.ranked


def test_clarifying_question_when_vague(world):
    matcher, _, patients = world
    turn = ChatAgent(matcher, patients[0], use_claude=False).send("hello, I need help")
    assert not turn.ranked and "?" in turn.text


def test_keyword_intake_extracts_explicit_prefs_only(world):
    _, _, patients = world
    r = keyword_intake("I have knee pain, need an orthopedic doctor within 10 miles", patients[0])
    assert r.max_distance_miles == 10 and "Orthopedic Surgery" in r.specialties
    assert not r.hard_prefs and not r.soft_prefs
    r2 = keyword_intake("heartburn, I would like a female doctor", patients[0])
    assert r2.soft_prefs.get("gender") == "F"
    r4 = keyword_intake("knee pain, preferably a woman", patients[0])
    assert r4.soft_prefs.get("gender") == "F"
    assert keyword_intake("I'd prefer a male doctor for my back", patients[0]).soft_prefs.get("gender") == "M"
    r3 = keyword_intake("heartburn, must be a female doctor only", patients[0])
    assert r3.hard_prefs.get("gender") == "F"


def test_condition_names_and_typos_recognized(world):
    matcher, _, patients = world
    r = keyword_intake("migraine, axiety and depression last 12 months", patients[0])
    assert not r.clarifying_question
    assert {"Neurology", "Psychiatry"} <= set(r.specialties)
    r2 = keyword_intake("I am having migraine", patients[0])
    assert r2.specialties[0] == "Neurology" and not r2.clarifying_question
    turn = ChatAgent(matcher, patients[0], use_claude=False).send("I am having migraine")
    assert turn.ranked


def test_end_to_end_chat_returns_ranked_list(world):
    matcher, _, patients = world
    turn = ChatAgent(matcher, patients[3], use_claude=False).send("I have heartburn, any gastroenterologist within 60 miles")
    assert turn.ranked and turn.request_id
    assert all(r.provider.specialty == "Gastroenterology" for r in turn.ranked)
    assert all(turn.explanations[r.provider.id] for r in turn.ranked)


def test_ndcg_and_grade():
    labels = np.array([3, 2, 1, 0, 0])
    assert ndcg_at_k(np.array([5, 4, 3, 2, 1.0]), labels) == pytest.approx(1.0)
    assert ndcg_at_k(np.array([1, 2, 3, 4, 5.0]), labels) < 0.7
    g = grade(np.arange(20, dtype=float))
    assert (g == 3).sum() == 2 and set(g) <= {0, 1, 2, 3}


def test_true_utility_vectorized():
    X = np.zeros((4, len(FEATURES)), np.float32)
    assert true_utility(X).shape == (4,)

import pytest
import pandas as pd
from pathlib import Path

from recommender.models.hybrid import HybridRecommender
from recommender.evaluation import (
    precision_at_k,
    ndcg_at_k,
    diversity
)

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def model():
    students = pd.read_csv(DATA / "students.csv")
    programs = pd.read_csv(DATA / "programs.csv")
    admissions = pd.read_csv(DATA / "admissions.csv")

    return HybridRecommender().fit(
        students, programs, admissions
    )


@pytest.fixture
def profile(model):
    return {
        "gpa": 3.8,
        "gre": 325,
        "toefl": 110,
        "budget_usd": float((model.programs["tuition_usd"] + model.programs["living_cost_usd"]).max()) + 1000,
        "field": "Data Science",
        "interests": "AI machine learning statistics",
        "countries": ["USA", "Canada", "UK",
                      "Germany", "Australia"]
    }


def test_collaborative_score(model, profile):
    score = model.cf.predict(profile, model.programs.iloc[0]["program_id"])
    assert 0 <= score <= 1


def test_content_embeddings(model):
    assert model.content.embeddings.shape == (len(model.programs), 384)


def test_hybrid_recommendations(model, profile):
    results = model.rank(profile)
    assert len(results) > 0
    assert len(results) <= 10

    for result in results:
        assert 0 <= result["score"] <= 1
        assert result["reasons"]


def test_budget_constraint(model, profile):
    eligible = model.programs[
        model.programs["field"] == profile["field"]
    ]
    profile["budget_usd"] = float(
        (eligible["tuition_usd"] + eligible["living_cost_usd"]).min()
    )

    results = model.rank(profile)
    assert results

    for result in results:
        assert result["estimated_cost_usd"] <= profile["budget_usd"] + 0.01


def test_tier_classification():
    assert HybridRecommender.get_tier(0.30) == "Reach"
    assert HybridRecommender.get_tier(0.50) == "Match"
    assert HybridRecommender.get_tier(0.75) == "Safety"


def test_ranking_order(model, profile):
    results = model.rank(profile)

    scores = [r["score"] for r in results]

    assert scores == sorted(scores, reverse=True)


def test_candidate_filter(model, profile):
    results = model.rank(
        profile,
        candidate_ids=[model.programs.iloc[0]["program_id"]]
    )

    assert len(results) == 1
    assert results[0]["program_id"] == model.programs.iloc[0]["program_id"]


def test_empty_candidates(model, profile):
    assert model.rank(profile, candidate_ids=[]) == []


def test_precision():
    assert precision_at_k(
        ["A", "B", "C"], {"A", "B"}, 3
    ) == pytest.approx(2 / 3)


def test_ndcg():
    assert ndcg_at_k(
        ["A", "B"], {"A", "B"}, 2
    ) == pytest.approx(1.0)


def test_diversity():
    assert diversity(
        ["A", "B"],
        {"A": "USA", "B": "Canada"}
    ) == 1.0


def test_popularity_penalty(model, profile):
    pid = sorted(model.popular_programs)[0]

    original = model.rank(
        profile, candidate_ids=[pid]
    )[0]

    adjusted = model.rank(
        profile,
        candidate_ids=[pid],
        popularity_penalty=0.05
    )[0]

    expected = max(0, original["score"] - 0.05)

    assert adjusted["score"] == pytest.approx(
        expected, abs=0.0001
    )
    assert adjusted["tier"] == original["tier"]


def test_nonpopular_program(model, profile):
    pid = sorted(
        set(model.programs["program_id"])
        - model.popular_programs
    )[0]

    original = model.rank(
        profile, candidate_ids=[pid]
    )[0]

    adjusted = model.rank(
        profile,
        candidate_ids=[pid],
        popularity_penalty=0.05
    )[0]

    assert adjusted["score"] == original["score"]
    assert adjusted["popularity_penalty"] == 0

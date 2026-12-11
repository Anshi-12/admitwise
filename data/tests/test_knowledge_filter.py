import pandas as pd

from data.knowledge_filter import KnowledgeFilter

PROGRAMS = pd.DataFrame([
    {"program_id": "A", "university": "U1", "program": "MS DS", "country": "USA", "field": "Data Science",
     "min_gpa": 3.0, "tuition_usd": 30000, "living_cost_usd": 12000},
    {"program_id": "B", "university": "U2", "program": "MS DS", "country": "Canada", "field": "Data Science",
     "min_gpa": 3.9, "tuition_usd": 20000, "living_cost_usd": 10000},
    {"program_id": "C", "university": "U3", "program": "MS DS", "country": "UK", "field": "Data Science",
     "min_gpa": 3.0, "tuition_usd": 25000, "living_cost_usd": 15000},
    {"program_id": "D", "university": "U4", "program": "MBA", "country": "USA", "field": "Business",
     "min_gpa": 3.0, "tuition_usd": 20000, "living_cost_usd": 10000},
    {"program_id": "E", "university": "U5", "program": "MS DS", "country": "USA", "field": "Data Science",
     "min_gpa": 3.0, "tuition_usd": 40000, "living_cost_usd": 20000},
    {"program_id": "F", "university": "U6", "program": "MS DS", "country": "Canada", "field": "Data Science",
     "min_gpa": 3.7, "tuition_usd": 30000, "living_cost_usd": 14000},
])
PROFILE = {"field": "data science", "gpa_4": 3.6, "budget_usd": 43000, "countries": ["US", "Canada"]}


def test_hard_and_soft_constraints():
    r = KnowledgeFilter(PROGRAMS).apply(PROFILE)
    assert r.candidate_ids == ["A", "F"]
    assert "country" in r.exclusion_counts and "field" in r.exclusion_counts
    assert any("minimum GPA" in m for m in r.excluded["B"])          # 3.9 > 3.6 + 0.2
    assert any("budget" in m for m in r.excluded["E"])                # 60k > 43k * 1.1
    assert any("reach" in n for n in r.notes["F"])                    # 3.7 within the margin
    assert any("over budget" in n for n in r.notes["F"])              # 44k within 10%


def test_projected_costs_override_current_cost():
    r = KnowledgeFilter(PROGRAMS).apply(PROFILE, projected_costs={"A": 90000})
    assert "A" not in r.candidate_ids and any("budget" in m for m in r.excluded["A"])


def test_relaxation_suggestions_when_nothing_fits():
    r = KnowledgeFilter(PROGRAMS).apply({**PROFILE, "budget_usd": 10000})
    assert r.candidate_ids == []
    assert any(t.startswith("Raise your budget") for t in r.relaxations)


def test_unknown_field_is_not_a_hard_constraint():
    r = KnowledgeFilter(PROGRAMS).apply({**PROFILE, "field": "Public Health"})
    assert "field" not in r.exclusion_counts
def test_toefl_requirement_is_enforced():
    programs = pd.DataFrame([
        {
            "program_id": "S",
            "country": "US",
            "field": "Computer Science",
            "min_gpa": None,
            "tuition_usd": 10000,
            "living_cost_usd": 10000,
            "toefl_min": 90,
        }
    ])

    model = KnowledgeFilter(programs)

    low_score_profile = {
        "field": "Computer Science",
        "countries": ["US"],
        "budget_usd": 50000,
        "english_test": {"test": "TOEFL", "score": 85},
    }

    low_score_result = model.apply(low_score_profile)

    assert low_score_result.candidate_ids == []
    assert "english" in low_score_result.exclusion_counts

    high_score_profile = {
        **low_score_profile,
        "english_test": {"test": "TOEFL", "score": 95},
    }

    high_score_result = model.apply(high_score_profile)

    assert high_score_result.candidate_ids == ["S"]


def test_english_check_reads_app_profile_key():
    programs = pd.DataFrame([{"program_id": "S", "country": "US", "field": "Computer Science", "min_gpa": None,
                              "tuition_usd": 10000, "living_cost_usd": 10000, "ielts_min": 7}])
    profile = {"field": "Computer Science", "countries": ["US"], "budget_usd": 50000,
               "english_test": {"type": "IELTS", "score": 6.5}}
    r = KnowledgeFilter(programs).apply(profile)
    assert r.candidate_ids == [] and "english" in r.exclusion_counts

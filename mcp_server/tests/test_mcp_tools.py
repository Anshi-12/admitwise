import asyncio

import pytest

from mcp_server import tools


def test_list_programs_has_real_catalogue():
    out = tools.list_programs()
    assert out["count"] >= 20
    assert all(p["program_id"] and p["university"] for p in out["programs"])
    de = tools.list_programs(country="Germany")
    assert de["count"] and all(p["country"] == "Germany" for p in de["programs"])


def test_recommend_programs_returns_tiers_and_constraints():
    out = tools.recommend_programs(field="Computer Science", gpa=3.7, budget_usd=140000,
                                   interests="machine learning security", countries=["US", "UK", "Germany"])
    assert "error" not in out
    assert out["constraints"]["total"] >= 20
    assert out["programs"], out.get("problems")
    for p in out["programs"]:
        assert p["tier"] in {"reach", "match", "safety"}
        assert p["cost_per_year_usd"] <= 140000 * 1.1


def test_recommend_programs_validates_input():
    out = tools.recommend_programs(field="", gpa=3.5, budget_usd=50000, interests="ai")
    assert "error" in out


def test_forecast_cost_by_id_and_by_name():
    a = tools.forecast_cost("DE-TUM-MSCINF")
    assert "error" not in a and any(s["kind"] == "forecast" for s in a["series"])
    b = tools.forecast_cost("Technical University of Munich")
    assert b["program_id"] == a["program_id"]
    assert "error" in tools.forecast_cost("NOT-A-PROGRAM")


def test_server_registers_four_tools():
    mcp = pytest.importorskip("mcp")  # noqa: F841
    from mcp_server.server import mcp as server

    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {"list_programs", "recommend_programs", "forecast_cost", "ask_visa_question"}

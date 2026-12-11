"""AdmitWise MCP server (stdio).

    python -m mcp_server.server          # an MCP client launches this; see mcp_server/README.md

Tools
  list_programs       the 20 real programs, with current and forecast yearly cost
  recommend_programs  knowledge-based filter -> hybrid recommender -> reach / match / safety
  forecast_cost       2027-28 cost forecast for one program (USD + INR, 80% intervals)
  ask_visa_question   cited answer from official visa pages, or an abstention
"""
from __future__ import annotations

import contextlib
import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from mcp_server import tools  # noqa: E402



def quiet(fn):
    """stdout is the MCP channel: send any print() from the models to stderr instead."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        with contextlib.redirect_stdout(sys.stderr):
            return fn(*a, **kw)
    return wrapper


mcp = MCPServer(
    name="admitwise",
    title="AdmitWise",
    instructions=(
        "AdmitWise recommends graduate programs to international students across the US, Canada, UK, "
        "Germany and Australia. Use recommend_programs for a shortlist (it needs field, GPA, budget and "
        "interests), forecast_cost for what a program will cost in 2027-28, and ask_visa_question for "
        "post-study work and visa rules. Visa answers come only from official sources; if the tool "
        "abstains, say so instead of guessing."
    ),
)


@mcp.tool()
@quiet
def list_programs(country: str | None = None, field: str | None = None) -> dict:
    """List AdmitWise's programs, optionally filtered by country (US, Canada, UK, Germany, Australia)
    and field (e.g. 'Computer Science', 'Data Science', 'Cybersecurity', 'Business')."""
    return tools.list_programs(country, field)


@mcp.tool()
@quiet
def recommend_programs(field: str, gpa: float, budget_usd: float, interests: str,
                       countries: list[str] | None = None, gpa_scale: float = 4.0,
                       english_test: str | None = None, english_score: float | None = None,
                       gre: int | None = None, top_k: int = 10) -> dict:
    """Recommend graduate programs for a student. Applies hard constraints (country, field, GPA,
    yearly budget incl. living costs, English score), then ranks with a hybrid model
    (collaborative filtering on past admissions + content similarity to interests + affordability)
    and labels each program reach, match or safety. gpa_scale is 4, 10 or 100. english_test is
    IELTS, TOEFL, PTE or Duolingo."""
    return tools.recommend_programs(field, gpa, budget_usd, interests, countries, gpa_scale,
                                    english_test, english_score, gre, top_k=top_k)


@mcp.tool()
@quiet
def forecast_cost(program_id: str) -> dict:
    """Forecast a program's yearly total cost (tuition + living) for 2027 and 2028 in USD and INR,
    with 80% intervals. Accepts a program id from list_programs or a university name."""
    return tools.forecast_cost(program_id)


@mcp.tool()
@quiet
def ask_visa_question(question: str, country: str | None = None) -> dict:
    """Answer a student visa / post-study work question from official government pages, with
    numbered citations. Returns abstained=true when the sources don't cover the question."""
    return tools.ask_visa_question(question, country)


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()

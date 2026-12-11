"""Knowledge-based filtering (Person 1).

Hard constraints remove programs a student cannot realistically take; soft constraints keep
the program but attach a note. Every excluded program carries the reason it was excluded,
and when nothing passes, the filter suggests which constraint to relax and how many programs
that would add (the "repair" step of a knowledge-based recommender, Aggarwal ch. 5).

    from data.knowledge_filter import KnowledgeFilter
    result = KnowledgeFilter(programs).apply(profile, projected_costs)
    result.candidate_ids   # pass to HybridRecommender.rank(candidate_ids=...)

Constraints
    country   program country must be one the student chose                        (hard)
    field     program field must match the student's field, when it is a known field (hard)
    gpa       GPA (4.0 scale) below the program minimum by more than GPA_MARGIN     (hard)
              below the minimum by up to GPA_MARGIN                                 (soft: "reach on GPA")
    budget    projected yearly cost above budget by more than BUDGET_SLACK          (hard)
              above budget by up to BUDGET_SLACK                                    (soft: "slightly over budget")
    english   score below the program's english_min, only if the column exists     (hard)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

GPA_MARGIN = 0.20      # how far below a program's minimum GPA still counts as a reach
BUDGET_SLACK = 0.10    # 10% over budget is flagged, more is excluded

COUNTRY_ALIASES = {"USA": "US", "United States": "US", "United Kingdom": "UK", "GB": "UK"}


def _country(c: str) -> str:
    return COUNTRY_ALIASES.get(str(c), str(c))


@dataclass
class FilterResult:
    candidate_ids: list[str]
    excluded: dict[str, list[str]] = field(default_factory=dict)
    notes: dict[str, list[str]] = field(default_factory=dict)
    exclusion_counts: dict[str, int] = field(default_factory=dict)
    relaxations: list[str] = field(default_factory=list)
    total: int = 0

    def summary(self) -> str:
        parts = ", ".join(f"{k} {n}" for k, n in sorted(self.exclusion_counts.items(), key=lambda kv: -kv[1]))
        return f"{len(self.candidate_ids)} of {self.total} programs meet your constraints" + (
            f" · reasons for exclusion: {parts}" if parts else "")


class KnowledgeFilter:
    def __init__(self, programs: pd.DataFrame):
        df = programs.copy()
        df["program_id"] = df["program_id"].astype(str)
        df["country"] = df["country"].map(_country)
        self.programs = df
        self.fields = sorted(df["field"].dropna().unique()) if "field" in df.columns else []

    # -- profile helpers -------------------------------------------------
    def _field(self, profile: dict) -> str | None:
        f = (profile.get("field") or "").strip().lower()
        return next((k for k in self.fields if k.lower() == f), None)

    @staticmethod
    def _gpa4(profile: dict) -> float | None:
        if profile.get("gpa_4"):
            return float(profile["gpa_4"])
        g, scale = profile.get("gpa"), profile.get("gpa_scale") or 4.0
        return float(g) / float(scale) * 4.0 if g else None

    # -- evaluation ------------------------------------------------------
    def _check(self, row: dict, profile: dict, cost: float | None, field_match: str | None,
               countries: set[str], gpa4: float | None, budget: float | None) -> tuple[list[tuple[str, str]], list[str]]:
        hard: list[tuple[str, str]] = []
        soft: list[str] = []
        if countries and row["country"] not in countries:
            hard.append(("country", f"in {row['country']}, which isn't one of your countries"))
        if field_match and row.get("field") != field_match:
            hard.append(("field", f"a {row.get('field')} program, not {field_match}"))
        if gpa4 is not None and pd.notna(row.get("min_gpa")):
            gap = float(row["min_gpa"]) - gpa4
            if gap > GPA_MARGIN:
                hard.append(("gpa", f"minimum GPA {row['min_gpa']:.2f} vs your {gpa4:.2f}"))
            elif gap > 0:
                soft.append(f"GPA {gpa4:.2f} is just under the {row['min_gpa']:.2f} minimum (reach)")
        if budget and cost is not None:
            if cost > budget * (1 + BUDGET_SLACK):
                hard.append(("budget", f"about ${cost:,.0f}/year vs your ${budget:,.0f} budget"))
            elif cost > budget:
                soft.append(f"about ${cost - budget:,.0f}/year over budget")
        eng = profile.get("english_test") or {}
        # the app's profile stores the test as "type"; older callers used "test"
        test_name = str(eng.get("type") or eng.get("test") or "").strip().lower()
        score = eng.get("score")

        requirement_column = {
            "toefl": "toefl_min",
            "ielts": "ielts_min",
        }.get(test_name)

        if requirement_column and score is not None:
            minimum = row.get(requirement_column)

            if pd.notna(minimum) and float(score) < float(minimum):
                hard.append(
                    (
                        "english",
                        f"{test_name.upper()} minimum {minimum} vs your {score}",
                    )
                )
        return hard, soft

    def apply(self, profile: dict, projected_costs: dict[str, float] | None = None) -> FilterResult:
        projected_costs = projected_costs or {}
        countries = {_country(c) for c in profile.get("countries", [])}
        field_match = self._field(profile)
        gpa4 = self._gpa4(profile)
        budget = float(profile["budget_usd"]) if profile.get("budget_usd") else None

        res = FilterResult(candidate_ids=[], total=len(self.programs))
        failed_by: dict[str, list[str]] = {}
        for row in self.programs.to_dict(orient="records"):
            pid = row["program_id"]
            cost = projected_costs.get(pid)
            if cost is None and pd.notna(row.get("tuition_usd")) and pd.notna(row.get("living_cost_usd")):
                cost = float(row["tuition_usd"]) + float(row["living_cost_usd"])
            hard, soft = self._check(row, profile, cost, field_match, countries, gpa4, budget)
            if hard:
                res.excluded[pid] = [msg for _, msg in hard]
                failed_by[pid] = [k for k, _ in hard]
                for k, _ in hard:
                    res.exclusion_counts[k] = res.exclusion_counts.get(k, 0) + 1
            else:
                res.candidate_ids.append(pid)
                if soft:
                    res.notes[pid] = soft
        res.relaxations = self._relaxations(failed_by, profile, projected_costs) if len(res.candidate_ids) < 3 else []
        return res

    def _relaxations(self, failed_by: dict[str, list[str]], profile: dict, costs: dict[str, float]) -> list[str]:
        """Which single constraint, if dropped, would add the most programs?"""
        tips = []
        labels = {"country": "add more countries", "field": "consider a related field",
                  "gpa": "include programs further above your GPA", "budget": "raise your budget",
                  "english": "retake the English test"}
        for key, label in labels.items():
            gained = [pid for pid, keys in failed_by.items() if keys == [key]]
            if not gained:
                continue
            tip = f"{label.capitalize()}: {len(gained)} more program(s) would qualify"
            if key == "budget":
                need = []
                for pid in gained:
                    row = self.programs.loc[self.programs["program_id"] == pid].iloc[0]
                    need.append(costs.get(pid, float(row["tuition_usd"]) + float(row["living_cost_usd"])))
                tip += f" (the cheapest needs about ${min(need):,.0f}/year)"
            tips.append(tip)
        return sorted(tips, key=lambda t: -int(t.split(": ")[1].split(" ")[0]))

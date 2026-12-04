import json
import pandas as pd
import numpy as np
from pathlib import Path

from recommender.models.collaborative import CollaborativeFiltering
from recommender.models.content_based import ContentBasedFiltering


class HybridRecommender:

    def __init__(self):
        self.cf = CollaborativeFiltering(k=20)
        self.content = ContentBasedFiltering()

    def fit(self, students, programs, admissions):
        self.programs = programs.copy()
        self.cf.fit(students, admissions)
        self.popular_programs = set(
            admissions["program_id"]
            .value_counts()
            .head(10)
            .index
        )
        self.content.fit(programs)
        return self

    @staticmethod
    def get_tier(admission_score):
        if admission_score >= 0.75:
            return "Safety"
        elif admission_score >= 0.50:
            return "Match"
        return "Reach"

    def rank(self, profile, candidate_ids=None,
             forecast_costs=None, top_k=10, popularity_penalty=0.0):

        candidates = self.programs.copy()
        forecast_costs = forecast_costs or {}

        if candidate_ids is not None:
            candidates = candidates[
                candidates["program_id"].isin(candidate_ids)
            ]

        else:
            # Temporary filter until Person 1 integrates
            # the official knowledge-based filter.

            if profile.get("field"):
                candidates = candidates[
                    candidates["field"] == profile["field"]
                ]

            countries = profile.get("countries", [])

            if isinstance(countries, str):
                countries = [countries]

            if countries:
                candidates = candidates[
                    candidates["country"].isin(countries)
                ]

            if profile.get("gpa") is not None:
                candidates = candidates[
                    pd.to_numeric(candidates["min_gpa"], errors="coerce").fillna(3.0) <= profile["gpa"]
                ]

        content_scores = self.content.score_all(profile)

        budget = profile.get("budget_usd")
        results = []

        for _, program in candidates.iterrows():

            pid = program["program_id"]

            current_cost = float(
                program["tuition_usd"] +
                program["living_cost_usd"]
            )

            total_cost = float(
                forecast_costs.get(pid, current_cost)
            )

            if budget is not None and total_cost > budget:
                continue

            cf_score = self.cf.predict(profile, pid)

            content_score = content_scores.get(pid, 0.0)

            if budget is not None and budget > 0:
                affordability = float(np.clip(
                    1 - total_cost / budget, 0, 1
                ))
            else:
                affordability = 0.5

            hybrid_score = (
                0.55 * cf_score +
                0.35 * content_score +
                0.10 * affordability
            )

            penalty = (
                popularity_penalty
                if pid in self.popular_programs
                else 0.0
            )

            hybrid_score = max(0.0, hybrid_score - penalty)

            tier = self.get_tier(cf_score)

            reasons = [
                f"Estimated admission score: {cf_score:.1%}",
                f"Interest similarity: {content_score:.1%}",
                f"Estimated cost: ${total_cost:,.0f}"
            ]

            if budget is not None:
                reasons.append("Within student budget")

            results.append({
                "program_id": str(pid),
                "university": str(program["university"]),
                "program": str(program["program"]),
                "country": str(program["country"]),
                "score": round(hybrid_score, 4),
                "cf_score": round(cf_score, 4),
                "content_score": round(content_score, 4),
                "affordability_score": round(affordability, 4),
                "estimated_cost_usd": round(total_cost, 2),
                "tier": tier,
                "popularity_penalty": round(penalty, 4),
                "reasons": reasons
            })

        results.sort(
            key=lambda x: (-x["score"], x["program_id"])
        )

        return results[:top_k]


if __name__ == "__main__":

    data_dir = Path(__file__).resolve().parents[1] / "data"

    students = pd.read_csv(data_dir / "students.csv")
    programs = pd.read_csv(data_dir / "programs.csv")
    admissions = pd.read_csv(data_dir / "admissions.csv")

    print("Initializing hybrid recommender...")

    model = HybridRecommender()
    model.fit(students, programs, admissions)

    profile = {
        "gpa": 3.5,
        "gre": 320,
        "toefl": 105,
        "budget_usd": 80000,
        "field": "Data Science",
        "interests": "machine learning AI statistics",
        "countries": [
            "USA", "Canada", "UK",
            "Germany", "Australia"
        ]
    }

    recommendations = model.rank(profile)

    print("\nHYBRID RECOMMENDATION RESULTS")
    print("=" * 65)

    for tier in ["Reach", "Match", "Safety"]:

        print(f"\n{tier.upper()} PROGRAMS")
        print("-" * 65)

        matching = [
            r for r in recommendations
            if r["tier"] == tier
        ]

        if not matching:
            print("No matching programs in this tier.")

        for r in matching:
            print(
                f'{r["program_id"]} | '
                f'{r["university"]} | '
                f'{r["country"]} | '
                f'Score: {r["score"]:.4f} | '
                f'Cost: ${r["estimated_cost_usd"]:,.0f}'
            )

    output = data_dir / "recommendations.json"

    with open(output, "w") as f:
        json.dump(recommendations, f, indent=4)

    print("\nJSON output saved to:", output)
    print("Total recommendations:", len(recommendations))

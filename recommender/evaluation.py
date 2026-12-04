import json
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations
from sklearn.model_selection import train_test_split

from recommender.models.hybrid import HybridRecommender


K = 5
DATA = Path(__file__).resolve().parent / "data"


def precision_at_k(ranked, relevant, k=K):
    return sum(p in relevant for p in ranked[:k]) / k


def ndcg_at_k(ranked, relevant, k=K):
    dcg = sum(
        int(pid in relevant) / np.log2(i + 2)
        for i, pid in enumerate(ranked[:k])
    )

    ideal = sum(
        1 / np.log2(i + 2)
        for i in range(min(len(relevant), k))
    )

    return dcg / ideal if ideal else 0.0


def diversity(ranked, country_map):
    pairs = list(combinations(ranked, 2))

    if not pairs:
        return 0.0

    return sum(
        country_map[a] != country_map[b]
        for a, b in pairs
    ) / len(pairs)


def evaluate():

    students = pd.read_csv(DATA / "students.csv")
    programs = pd.read_csv(DATA / "programs.csv")
    admissions = pd.read_csv(DATA / "admissions.csv")

    train_students, test_students = train_test_split(
        students,
        test_size=0.2,
        random_state=42
    )

    train_admissions = admissions[
        admissions["student_id"].isin(
            train_students["student_id"]
        )
    ]

    test_admissions = admissions[
        admissions["student_id"].isin(
            test_students["student_id"]
        )
    ]

    print("Training recommender models...")

    model = HybridRecommender()
    model.fit(
        train_students,
        programs,
        train_admissions
    )

    country_map = programs.set_index(
        "program_id"
    )["country"].to_dict()

    tuition_map = programs.set_index(
        "program_id"
    )["tuition_usd"].to_dict()

    costs = (
        programs.set_index("program_id")["tuition_usd"]
        + programs.set_index("program_id")["living_cost_usd"]
    ).to_dict()

    popular = set(
        train_admissions["program_id"]
        .value_counts()
        .head(10)
        .index
    )

    methods = [
        "Tuition-only",
        "Collaborative",
        "Content-based",
        "Hybrid",
        "Hybrid (Adjusted)"
    ]

    results = {method: [] for method in methods}
    recommended = {method: set() for method in methods}

    evaluated = 0
    skipped = 0
    candidate_counts = []

    for _, student in test_students.iterrows():

        profile = student.to_dict()

        history = test_admissions[
            test_admissions["student_id"]
            == student["student_id"]
        ]

        candidate_ids = [
            pid for pid in history["program_id"].unique()
            if costs[pid] <= profile["budget_usd"]
        ]

        relevant = set(
            history.loc[
                (history["admitted"] == 1)
                & history["program_id"].isin(candidate_ids),
                "program_id"
            ]
        )

        if not candidate_ids or not relevant:
            skipped += 1
            continue

        evaluated += 1
        candidate_counts.append(len(candidate_ids))

        baseline = sorted(
            candidate_ids,
            key=lambda pid: (tuition_map[pid], pid)
        )[:K]

        collaborative = [
            row["program_id"]
            for row in model.cf.recommend(
                profile, candidate_ids
            )[:K]
        ]

        content_scores = model.content.score_all(profile)

        content = sorted(
            candidate_ids,
            key=lambda pid: (-content_scores[pid], pid)
        )[:K]

        hybrid = [
            row["program_id"]
            for row in model.rank(
                profile,
                candidate_ids=candidate_ids,
                top_k=K
            )
        ]

        adjusted = [
            row["program_id"]
            for row in model.rank(
                profile,
                candidate_ids=candidate_ids,
                top_k=K,
                popularity_penalty=0.05
            )
        ]

        rankings = {
            "Tuition-only": baseline,
            "Collaborative": collaborative,
            "Content-based": content,
            "Hybrid": hybrid,
            "Hybrid (Adjusted)": adjusted
        }

        for method, ranked in rankings.items():

            recommended[method].update(ranked)

            results[method].append({
                "Precision@5": precision_at_k(
                    ranked, relevant
                ),
                "NDCG@5": ndcg_at_k(
                    ranked, relevant
                ),
                "Diversity": diversity(
                    ranked, country_map
                ),
                "Popularity Exposure": (
                    sum(pid in popular for pid in ranked)
                    / len(ranked)
                    if ranked else 0.0
                )
            })

    if evaluated == 0:
        raise ValueError("No evaluable test students.")

    summary = []

    for method in methods:

        metrics = pd.DataFrame(
            results[method]
        ).mean().to_dict()

        metrics["Coverage"] = (
            len(recommended[method]) / len(programs)
        )

        summary.append({
            "Model": method,
            **metrics
        })

    report = pd.DataFrame(summary)

    print("\nRECOMMENDER SYSTEM EVALUATION")
    print("=" * 75)
    print("Training students:", len(train_students))
    print("Test students:", len(test_students))
    print("Evaluated students:", evaluated)
    print("Skipped students:", skipped)
    print("Average candidates:", round(
        np.mean(candidate_counts), 2
    ))
    print("Students with fewer than 5 candidates:",
          sum(n < K for n in candidate_counts))

    print("\nMODEL COMPARISON")
    print(report.round(4).to_string(index=False))

    report.to_csv(
        DATA / "evaluation_results.csv",
        index=False
    )

    with open(DATA / "evaluation_results.json", "w") as f:
        json.dump({
            "data_type": "real_programs_synthetic_admissions",
            "evaluated_students": evaluated,
            "skipped_students": skipped,
            "metrics": summary
        }, f, indent=4)

    print("\nEvaluation results saved successfully.")


if __name__ == "__main__":
    evaluate()

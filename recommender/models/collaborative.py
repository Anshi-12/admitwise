import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss


class CollaborativeFiltering:

    FEATURES = ["gpa", "gre", "toefl", "budget_usd"]

    def __init__(self, k=20):
        self.k = k

    def fit(self, students, admissions):
        self.history = admissions.merge(
            students, on="student_id", how="inner"
        )

        self.mean = students[self.FEATURES].mean()
        self.scale = students[self.FEATURES].std().replace(0, 1).fillna(1)

        self.global_rate = float(
            self.history["admitted"].mean()
        )

        self.program_groups = {
            pid: group
            for pid, group in self.history.groupby("program_id")
        }

        return self

    def predict(self, profile, program_id):
        candidates = self.program_groups.get(program_id)

        if candidates is None or candidates.empty:
            return self.global_rate

        target = np.array([
            float(profile.get(f, self.mean[f]))
            for f in self.FEATURES
        ])

        values = candidates[self.FEATURES].to_numpy(dtype=float)

        distances = np.mean(
            ((values - target) / self.scale.to_numpy()) ** 2,
            axis=1
        )

        if profile.get("field"):
            distances += (
                candidates["field"] != profile["field"]
            ).to_numpy(dtype=float)

        nearest = np.argsort(distances)[:self.k]

        weights = 1 / (1 + distances[nearest])

        outcomes = candidates["admitted"].to_numpy()[nearest]

        prior = candidates["admitted"].mean()

        score = (
            np.sum(weights * outcomes) + 3 * prior
        ) / (np.sum(weights) + 3)

        return float(np.clip(score, 0, 1))

    def recommend(self, profile, program_ids):
        results = []

        for pid in program_ids:
            results.append({
                "program_id": pid,
                "cf_score": round(self.predict(profile, pid), 4)
            })

        return sorted(
            results,
            key=lambda x: x["cf_score"],
            reverse=True
        )


if __name__ == "__main__":

    data_dir = Path(__file__).resolve().parents[1] / "data"

    students = pd.read_csv(data_dir / "students.csv")
    programs = pd.read_csv(data_dir / "programs.csv")
    admissions = pd.read_csv(data_dir / "admissions.csv")

    train_students, test_students = train_test_split(
        students, test_size=0.2, random_state=42
    )

    train_admissions = admissions[
        admissions["student_id"].isin(train_students["student_id"])
    ]

    test_admissions = admissions[
        admissions["student_id"].isin(test_students["student_id"])
    ]

    model = CollaborativeFiltering(k=20)
    model.fit(train_students, train_admissions)

    test_records = test_admissions.merge(
        test_students, on="student_id"
    )

    probabilities = [
        model.predict(row.to_dict(), row["program_id"])
        for _, row in test_records.iterrows()
    ]

    predictions = [int(p >= 0.5) for p in probabilities]

    print("\nCOLLABORATIVE FILTERING RESULTS")
    print("-" * 40)
    print("Training records:", len(train_admissions))
    print("Testing records:", len(test_admissions))
    print("Accuracy:", round(
        accuracy_score(test_records["admitted"], predictions), 4
    ))
    print("ROC-AUC:", round(
        roc_auc_score(test_records["admitted"], probabilities), 4
    ))
    print("Brier Score:", round(
        brier_score_loss(test_records["admitted"], probabilities), 4
    ))

    profile = {
        "gpa": 3.5,
        "gre": 320,
        "toefl": 105,
        "budget_usd": 45000,
        "field": "Data Science"
    }

    recommendations = model.recommend(
        profile, programs["program_id"].tolist()
    )

    print("\nTOP 10 RECOMMENDATIONS")
    print(pd.DataFrame(recommendations[:10]).to_string(index=False))

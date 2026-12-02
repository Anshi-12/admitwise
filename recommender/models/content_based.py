import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer


class ContentBasedFiltering:

    def __init__(self):
        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    def fit(self, programs):
        self.programs = programs.reset_index(drop=True).copy()

        self.texts = (
            self.programs["program"].fillna("") + " " +
            self.programs["field"].fillna("") + " " +
            self.programs["description"].fillna("")
        ).tolist()

        self.embeddings = self.model.encode(
            self.texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        self.index = {
            pid: i
            for i, pid in enumerate(self.programs["program_id"])
        }

        return self

    def score_all(self, profile):

        query = (
            str(profile.get("field", "")) + " " +
            str(profile.get("interests", ""))
        ).strip()

        if not query:
            return {
                pid: 0.5 for pid in self.index
            }

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        similarities = self.embeddings @ query_embedding

        return {
            pid: float(np.clip(similarities[i], 0, 1))
            for pid, i in self.index.items()
        }

    def predict(self, profile, program_id):
        return self.score_all(profile).get(program_id, 0.0)

    def recommend(self, profile, top_k=10):

        scores = self.score_all(profile)
        results = self.programs.copy()

        results["content_score"] = results["program_id"].map(
            scores
        )

        return results.sort_values(
            "content_score",
            ascending=False
        ).head(top_k)


if __name__ == "__main__":

    data_dir = Path(__file__).resolve().parents[1] / "data"

    programs = pd.read_csv(data_dir / "programs.csv")

    print("Loading embedding model...")

    model = ContentBasedFiltering()

    print("Generating program embeddings...")

    model.fit(programs)

    profile = {
        "field": "Data Science",
        "interests": "machine learning deep learning statistics AI"
    }

    results = model.recommend(profile)

    print("\nCONTENT-BASED FILTERING RESULTS")
    print("-" * 50)

    print("Indexed programs:", len(programs))
    print("Embedding dimension:", model.embeddings.shape[1])

    print("\nTOP 10 MATCHING PROGRAMS")

    print(results[
        ["program_id", "program", "country", "content_score"]
    ].to_string(index=False))

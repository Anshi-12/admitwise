import numpy as np
import pandas as pd
from pathlib import Path


class _TfidfEncoder:
    """Fallback when sentence-transformers / PyTorch can't load (e.g. a missing DLL on Windows).
    Same encode() interface: L2-normalised TF-IDF vectors, so the dot product is cosine similarity."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.fitted = False

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        single = isinstance(texts, str)
        batch = [texts] if single else list(texts)
        if not self.fitted:
            m = self.vec.fit_transform(batch)
            self.fitted = True
        else:
            m = self.vec.transform(batch)
        arr = m.toarray()
        return arr[0] if single else arr


def _load_encoder():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("all-MiniLM-L6-v2"), "sentence-transformers all-MiniLM-L6-v2"
    except Exception as e:  # ImportError, or OSError when torch's DLLs fail to load
        print(f"[content] sentence-transformers unavailable ({e.__class__.__name__}); using TF-IDF")
        return _TfidfEncoder(), "TF-IDF (fallback)"


class ContentBasedFiltering:

    def __init__(self):
        self.model, self.backend = _load_encoder()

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

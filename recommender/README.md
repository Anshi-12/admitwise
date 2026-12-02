# AdmitWise — Recommendation Engine

## Person 2: Recommender Models

CMPE 256 — University Recommender System

## Features

- Profile-based collaborative filtering
- Semantic content-based filtering
- MiniLM 384-dimensional embeddings
- Hybrid recommendation engine
- Budget-aware ranking
- Reach, Match and Safety classification
- Explainable recommendation results
- JSON output for frontend integration
- Offline evaluation and automated testing

## Hybrid Ranking

Hybrid Score =
0.55 * Collaborative Score +
0.35 * Content Score +
0.10 * Affordability Score

Admission score determines the recommendation tier.
Safety does not guarantee admission.

## Installation

Run from the repository root:

python3 -m venv .venv
source .venv/bin/activate
pip install -r recommender/requirements.txt

## Execution

python -m recommender.data.generate_data
python -m recommender.models.collaborative
python -m recommender.models.content_based
python -m recommender.models.hybrid
python -m recommender.evaluation
python -m recommender.visualize
python -m pytest recommender/tests -v

## Preliminary Evaluation

| Model | Precision@5 | NDCG@5 | Coverage |
|---|---:|---:|---:|
| Rankings-only | 0.516 | 0.7198 | 76% |
| Collaborative | 0.576 | 0.8250 | 80% |
| Content-based | 0.564 | 0.7932 | 88% |
| Hybrid | 0.576 | 0.8178 | 84% |

Hybrid improvement over rankings-only baseline:

- Precision@5: 11.63%
- NDCG@5: 13.61%
- Coverage: 8 percentage points

## Testing

11 automated tests passed.

## Integration Interface

HybridRecommender.fit(students, programs, admissions)

HybridRecommender.rank(
    profile,
    candidate_ids=None,
    forecast_costs=None,
    top_k=10
)

Output: ranked programs with scores, tiers,
estimated costs and recommendation reasons.

## Current Status and Limitations

The standalone prototype is operational.

Current development data is synthetic:
- 50 university programs
- 300 student profiles
- 3000 admission outcomes

Evaluation uses held-out students and admission
outcomes as a proxy for relevance.

Real dataset integration, shared schema alignment,
forecast integration, popularity bias mitigation
and final validation are pending.

Synthetic evaluation results do not establish
real-world admission prediction accuracy.

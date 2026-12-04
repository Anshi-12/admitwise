# AdmitWise - Person 2 Recommendation Engine

## Features

- Collaborative filtering
- Content-based filtering using MiniLM embeddings
- Hybrid recommendation engine
- Budget-aware ranking
- Reach, Match and Safety classification
- Popularity bias mitigation
- Explainable JSON recommendations
- Offline evaluation and automated testing

## Dataset

- 20 real university programs
- 5 countries
- 4 academic fields
- 300 synthetic student profiles
- 3000 synthetic admission outcomes

The source program table is provided by Person 1
at data/programs.csv.

Missing GPA values use 3.0 as a prototype
assumption, not an official admission requirement.

Missing university rankings are handled by using
a tuition-only evaluation baseline.

## Hybrid Ranking

Hybrid Score =
0.55 * Collaborative Score +
0.35 * Content Score +
0.10 * Affordability Score

An optional popularity penalty of 0.05 is applied
to frequently applied-to programs.

## Evaluation Results

| Model | Precision@5 | NDCG@5 | Coverage | Diversity | Popularity Exposure |
|---|---:|---:|---:|---:|---:|
| Tuition-only | 0.4327 | 0.7907 | 0.65 | 0.4646 | 0.3605 |
| Collaborative | 0.4490 | 0.8663 | 0.70 | 0.4830 | 0.4095 |
| Content-based | 0.4204 | 0.8529 | 0.70 | 0.4952 | 0.3891 |
| Hybrid | 0.4204 | 0.8428 | 0.70 | 0.4810 | 0.3850 |
| Adjusted Hybrid | 0.4245 | 0.8476 | 0.70 | 0.4769 | 0.3687 |

## Evaluation Findings

- Adjusted hybrid NDCG improved by 7.2%
  compared with the tuition-only baseline.
- Popularity exposure decreased by 4.23%
  compared with the original hybrid model.
- Adjusted hybrid coverage reached 70%.
- Collaborative filtering achieved the highest
  precision and NDCG in this experiment.
- 49 held-out students were evaluated.
- 11 test students were excluded because they
  lacked eligible candidates or positive outcomes.

## Installation

python3 -m venv .venv
source .venv/bin/activate
pip install -r recommender/requirements.txt

## Execution

Run from the repository root after Person 1's
data/programs.csv is available.

python -m recommender.data.generate_data
python -m recommender.models.hybrid
python -m recommender.evaluation
python -m recommender.visualize
python -m pytest recommender/tests -v

## Testing

13 automated tests passed.

## Limitations

University programs are real, but student
profiles and admission outcomes are synthetic.

Admission scores and recommendation tiers are
experimental and do not represent validated
admission probabilities.

The evaluation uses known, budget-feasible
application records rather than the full catalog.

Final application integration and validation
using actual admission outcomes remain necessary.

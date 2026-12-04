# Integration contract

The app (Person 3) reads these files and functions. Build your output in these shapes and the app picks it up with no code changes. Columns marked *optional* are shown when present.

## Student profile (written by the app, read by everyone)

Saved to `app/data/profile.json` when the student submits the questionnaire. The demo persona is `app/demo_profile.json`.

```json
{
  "field": "Data Science",
  "degree": "Masters",
  "gpa": 9.3, "gpa_scale": 10.0, "gpa_4": 3.72,
  "english_test": {"type": "IELTS", "score": 7.5},
  "gre": 320, "gmat": null,
  "budget_usd": 45000,
  "countries": ["US", "Canada", "Germany"],
  "interests": "AI security, machine learning, healthcare analytics",
  "weights": {"fit": 0.4, "admit_chance": 0.3, "cost": 0.2, "post_study_work": 0.1}
}
```

`budget_usd` is the yearly total (tuition + living). `gpa_4` is the GPA normalised to a 4.0 scale. `weights` sum to 1.

## Person 1: `data/programs.csv`

| Column | Required | Example |
| --- | --- | --- |
| `program_id` | yes | `P001` (stable, used by every module) |
| `university` | yes | University of Toronto |
| `program_name` | yes | MSc Applied Computing |
| `country` | yes | one of `US`, `Canada`, `UK`, `Germany`, `Australia` |
| `field` | yes | Computer Science |
| `url` | for RAG | official program page; the RAG indexes it for "why this program?" |
| `tuition_usd`, `living_cost_usd`, `min_gpa`, `english_min` | optional | shown on the detail page |

## Person 1: `forecasting/output/forecasts.csv`

One row per program (or country), metric and year.

| Column | Required | Example |
| --- | --- | --- |
| `program_id` | yes (or `country` for country-level series) | `P001` |
| `metric` | yes | `tuition_usd`, `living_cost_usd`, `fx_inr_per_usd`, `acceptance_rate`, `research_output` |
| `year` | yes | 2027 |
| `value` | yes | 43400 |
| `low`, `high` | optional | forecast interval, drawn as a band |
| `kind` | optional | `history` or `forecast` (default `forecast`) |
| `country` | optional | for country-level rows, leave `program_id` empty |

## Shanila: recommender

Preferred: a function the app calls live.

```python
# recommender/__init__.py
def rank(profile: dict) -> list[dict]:
    ...
```

Fallback: the same list saved to `recommender/output/shortlist.json` (precomputed for `app/demo_profile.json`).

Each item:

```json
{"program_id": "P001", "tier": "match", "score": 0.82,
 "breakdown": {"cf": 0.40, "content": 0.30, "cost": 0.12},
 "reasons": ["Strong research match: machine learning", "Within budget"]}
```

| Key | Required | Notes |
| --- | --- | --- |
| `program_id` | yes | must exist in `data/programs.csv` |
| `tier` | yes | `reach`, `match` or `safety` |
| `score` | yes | 0–1, higher is better |
| `breakdown` | recommended | contribution of each technique; drawn as a stacked bar so the demo can point at each course topic |
| `reasons` | optional | short strings shown under the card |

Optional metrics for the Evaluation page: `recommender/output/eval.json`, for example

```json
{"hybrid": {"precision@10": 0.31, "ndcg@10": 0.42, "coverage": 0.58},
 "rankings_only_baseline": {"precision@10": 0.22, "ndcg@10": 0.30, "coverage": 0.12}}
```

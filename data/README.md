# data/ — knowledge-based filter (Person 1)

`KnowledgeFilter(programs).apply(profile, projected_costs)` returns the programs a student can realistically take, the reason each other program was excluded, soft notes (e.g. "GPA just under the minimum (reach)", "slightly over budget"), and, when few programs pass, which single constraint to relax and how many programs that would add.

| Constraint | Hard (excluded) | Soft (kept with a note) |
| --- | --- | --- |
| Country | not one of the student's countries | |
| Field | different field, when the student's field is a known one | |
| GPA | more than 0.20 below the program minimum (4.0 scale) | up to 0.20 below |
| Budget | projected cost more than 10% over budget | up to 10% over |
| English | below `english_min`, if the program table has that column | |

The app passes the result to Shanila's ranker as `candidate_ids`. Projected costs come from `forecasting/output/forecast_costs.json` when present, otherwise today's tuition + living cost.

Program data: the app reads `data/programs.csv` if it exists, otherwise Shanila's `recommender/data/programs.csv` (synthetic).

```bash
python -m pytest data/tests
```

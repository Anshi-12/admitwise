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

## Real program table: `data/programs.csv`

20 real graduate programs: US, Canada, UK, Germany and Australia × Computer Science, Data Science, Cybersecurity and Business. Rebuild it with `python -m data.build_programs`.

| Column | Meaning |
| --- | --- |
| `program_id`, `university`, `program`, `country`, `field`, `description` | What the recommender reads (same columns as Shanila's generator) |
| `tuition_usd`, `living_cost_usd` | Yearly amounts converted to USD |
| `tuition_source`, `tuition_source_type` | Link for every tuition figure; `official` = the university's own page (12 of 20), `third-party` = a named listing site (8 of 20, mostly Canada and Australia) |
| `living_source` | Each country's official student-visa living-cost requirement; US uses each university's cost-of-attendance budget |
| `ranking`, `min_gpa` | Left empty: no reliable per-program source |
| `tuition_local`, `currency`, `fx_usd_per_unit`, `fx_source`, `data_as_of` | Original amounts and the conversion used |

Admission outcomes are not part of this table. The recommender's applicants and admissions stay synthetic, generated against these real program IDs.

The app uses this table once the recommender has been rebuilt on it; until then it keeps showing the recommender's sample programs so the shortlist and program pages agree.

```bash
python -m pytest data/tests
```

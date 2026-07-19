# Grading Rubric — 100 points

## Autograded (85 points)

Each row below is one CI step / pytest marker. Within a step, points are
all-or-nothing (every test in that group must pass); partial credit
comes from how many of the 9 steps you pass, not from partial passes
within a step.

| # | CI step (pytest marker) | Covers | Points |
|---|---|---|---|
| 1 | `fundamentals_a` | variables, operators, control flow | 10 |
| 2 | `fundamentals_b` | data structures, error handling, file I/O | 10 |
| 3 | `numpy` | array creation, stats, normalization, slicing | 10 |
| 4 | `pandas_understanding` | loading data, dataset overview, descriptive stats, missing values, duplicates, dtypes | 15 |
| 5 | `pandas_manipulation` | filtering, grouping/aggregation, feature engineering | 10 |
| 6 | `ml_preprocessing` | categorical encoding, feature/target selection, train/test split | 10 |
| 7 | `ml_train_evaluate` | model training, evaluation metrics | 10 |
| 8 | `notebook_execution` | notebook runs top-to-bottom with no errors | 5 |
| 9 | `notebook_deliverables` | ≥4 saved plots, `results/metrics.json`, `## Report` section ≥150 words | 5 |

**Total autograded: 85**

## Manually Reviewed (15 points)

| Criterion | Points |
|---|---|
| Code readability: clear names, sensible comments where the *why* isn't obvious | 5 |
| Visualization quality: titles, axis labels, appropriate chart types for the question asked | 5 |
| Report quality: methodology/findings/conclusions are specific to *this* analysis (not generic filler), and findings are supported by the plots/metrics produced | 5 |

## How Scores Are Reported

`.github/workflows/classroom.yml` runs each pytest marker group as a
separate step using the `education/autograding` GitHub Classroom
action, then posts the combined result as a check run via
`education/autograding-grading-reporter`, which GitHub Classroom reads
automatically to populate its gradebook. The manual-review 15 points are
entered by the instructor directly in GitHub Classroom (or an LMS) after
reading the notebook.

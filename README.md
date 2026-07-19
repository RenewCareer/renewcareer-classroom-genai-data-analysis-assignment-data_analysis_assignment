# Data Analysis & Machine Learning Foundations — Assignment

Welcome! This assignment is a capstone check on the full **Python → Data
Analysis → Machine Learning** workflow, before you move on to Generative
AI topics. You'll work with a real, public dataset from GitHub — the
Titanic passenger manifest — and take it all the way from raw CSV to a
trained, evaluated classification model.

Your work is **autograded**: every time you push to your GitHub
Classroom repository, a GitHub Actions workflow runs your code against
the test suite in `tests/` and reports a score back to GitHub Classroom.
Run the exact same checks locally before you push (instructions below),
so there should be no surprises.

---

## 1. Learning Objectives

By completing this assignment you will demonstrate proficiency in:

| Area | Topics |
|---|---|
| Python Fundamentals | variables, data types, operators, I/O |
| Data Structures | lists, tuples, dictionaries, sets |
| Control Flow | conditionals, `for`/`while` loops, nesting |
| Functions | parameters, return values, modular code |
| Error Handling | `try` / `except` / `else` / `finally` |
| File Handling | reading/writing CSV and text files |
| NumPy | arrays, indexing/slicing, statistics |
| Pandas | DataFrames, filtering, sorting, grouping, aggregation |
| Understanding Data | dtypes, structure, descriptive statistics |
| Data Cleaning | missing values, duplicates, dtype fixes |
| EDA | summarizing data, trends, outliers, insights |
| Matplotlib | line, bar, histogram, scatter plots |
| Seaborn | statistical plots, correlation heatmaps |
| ML Foundations | classification vs. regression, feature/target selection, train/test split |
| Model Evaluation | accuracy, precision, recall, F1; interpreting and comparing results |

---

## 2. The Dataset

You will work with the classic **Titanic passenger manifest**, sourced
from the public GitHub repository
[`datasciencedojo/datasets`](https://github.com/datasciencedojo/datasets):

- Source file: https://github.com/datasciencedojo/datasets/blob/master/titanic.csv
- Raw CSV (what your code should read): https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv

A copy is already committed at [`data/titanic.csv`](data/titanic.csv) so
your code and the autograder work offline and reproducibly — **use the
local copy** (`data/titanic.csv`) in your code, not a network download.
See [`data/README.md`](data/README.md) for the full data dictionary and
known data-quality issues (missing values, etc.) you're expected to
handle.

891 rows, 12 columns, real missing data in `Age`, `Cabin`, and
`Embarked` — this is what makes it a good vehicle for the cleaning and
EDA sections below.

---

## 3. Repository Structure

```
├── data/
│   ├── titanic.csv              # the dataset (see data/README.md)
│   └── README.md                # data dictionary & source
├── src/
│   └── assignment.py            # <-- YOU EDIT THIS FILE (Parts 1-4)
├── notebook/
│   └── analysis_template.ipynb  # <-- YOU EDIT THIS FILE (Part 5)
├── tests/                       # autograder tests (read-only, do not edit)
├── docs/
│   └── rubric.md                # full points breakdown
├── requirements.txt
└── .github/workflows/classroom.yml  # CI that runs the autograder
```

---

## 4. What You Need To Do

### Part A — `src/assignment.py` (Parts 1-4)

Open [`src/assignment.py`](src/assignment.py). It contains ~28 function
stubs, grouped into four parts, each with a docstring that specifies
exactly what the function must accept and return:

1. **Python Fundamentals, Data Structures, Control Flow, Functions,
   Error Handling, File Handling** — small, self-contained functions
   (temperature conversion, number classification, word frequency
   counts, safe division with `try`/`except`/`else`/`finally`, reading
   and writing files, etc).
2. **NumPy** — array creation, descriptive statistics, normalization,
   slicing.
3. **Pandas / Understanding Data / Data Cleaning** — loading the
   dataset, summarizing its structure, handling missing values, removing
   duplicates, fixing dtypes, filtering, grouping/aggregating, and
   feature engineering (`FamilySize`).
4. **Machine Learning Foundations & Evaluation** — encoding categorical
   features, selecting features/target, train/test split, training a
   `LogisticRegression` classifier, and evaluating it with
   accuracy/precision/recall/F1.

**Do not rename functions, change their parameters, or change what they
return** — the autograder calls them directly by name. Replace every
`raise NotImplementedError` with working code.

### Part B — `notebook/analysis_template.ipynb` (Part 5)

Open the notebook. It already imports your `src/assignment.py` module
and has the plumbing (paths, a `save_plot()` helper, results
directories) set up for you. You need to:

1. Run the provided data-loading/cleaning/EDA cells (these call your
   Part A functions).
2. **Create at least 4 visualizations** and save each with
   `save_plot(fig, "name.png")`:
   - a Matplotlib bar or line chart (one example is done for you),
   - a Matplotlib histogram,
   - a Matplotlib scatter plot,
   - a Seaborn plot (e.g. a correlation heatmap or a distribution plot).
3. Run the ML section: encode features, split, train, evaluate — the
   provided code saves your metrics to `results/metrics.json`
   automatically.
4. **Fill in the `## Report` section at the end of the notebook** with a
   substantive (150+ words) written summary covering:
   - **Methodology** — what you did and why,
   - **Findings** — what the EDA/visualizations/model showed,
   - **Conclusions** — your takeaways and at least one limitation or
     next step.

---

## 5. Running the Autograder Locally

Before you push, run the same checks the CI will run:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name python3   # needed to execute the notebook

pytest                            # run everything
pytest -m fundamentals_a          # or just one section, e.g.
pytest -v                         # verbose output showing each test
```

Test markers (see [`pytest.ini`](pytest.ini)) map 1:1 to the CI steps
and the [rubric](docs/rubric.md):

`fundamentals_a`, `fundamentals_b`, `numpy`, `pandas_understanding`,
`pandas_manipulation`, `ml_preprocessing`, `ml_train_evaluate`,
`notebook_execution`, `notebook_deliverables`.

A failing test tells you exactly which function/behavior is wrong — read
the assertion message and the corresponding docstring in
`src/assignment.py`.

---

## 6. Grading

Total: **100 points**, split between the autograded test suite (see
[`docs/rubric.md`](docs/rubric.md) for the exact point breakdown per
section) and a manual review of your notebook's code quality, comments,
and written report. The autograder result appears as a GitHub Actions
check on every push and is reported to GitHub Classroom automatically.

---

## 7. Expected Deliverables

- [x] `src/assignment.py` — completed, all functions implemented.
- [x] `notebook/analysis_template.ipynb` — completed, executed
      top-to-bottom with outputs visible.
- [x] `data/titanic.csv` — already included; do not remove it.
- [x] `results/plots/*.png` — generated by your notebook (git-ignored;
      the CI regenerates these itself, you don't need to commit them).
- [x] `results/metrics.json` — generated by your notebook.
- [x] A written report (the `## Report` section inside the notebook).

## 8. Academic Integrity

You may use documentation (Python, NumPy, Pandas, Matplotlib, Seaborn,
scikit-learn official docs) and course materials. Do not copy another
student's `src/assignment.py` or notebook. If you use an AI assistant,
you must still understand and be able to explain every line you submit.

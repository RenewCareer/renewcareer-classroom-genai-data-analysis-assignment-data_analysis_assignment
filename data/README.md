# Dataset: Titanic Passenger Manifest

**File:** [`titanic.csv`](titanic.csv) (891 rows × 12 columns)

## Source

Public GitHub repository
[`datasciencedojo/datasets`](https://github.com/datasciencedojo/datasets):

- Repo file: https://github.com/datasciencedojo/datasets/blob/master/titanic.csv
- Raw CSV: https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv

The file committed in this directory is an unmodified copy of that raw
CSV, pinned here so the assignment and its autograder are reproducible
and work without network access. Always read `data/titanic.csv` (the
local copy) in your code — do not download it again at runtime.

## Data Dictionary

| Column | Type | Description |
|---|---|---|
| `PassengerId` | int | Unique row identifier |
| `Survived` | int | Target: 0 = did not survive, 1 = survived |
| `Pclass` | int | Ticket class: 1 = 1st, 2 = 2nd, 3 = 3rd (proxy for socio-economic status) |
| `Name` | str | Passenger name |
| `Sex` | str | `male` / `female` |
| `Age` | float | Age in years (**has missing values**) |
| `SibSp` | int | # of siblings/spouses aboard |
| `Parch` | int | # of parents/children aboard |
| `Ticket` | str | Ticket number |
| `Fare` | float | Passenger fare |
| `Cabin` | str | Cabin number (**mostly missing**) |
| `Embarked` | str | Port of embarkation: C = Cherbourg, Q = Queenstown, S = Southampton (**a couple missing values**) |

## Known Data-Quality Issues (by design)

This dataset is a good fit for the assignment's Data Cleaning section
precisely because it has real issues to handle:

- **Missing values**: `Age` (~20% of rows), `Cabin` (~77% of rows),
  `Embarked` (2 rows).
- **Mixed types across columns**: numeric identifiers (`Pclass`) that
  are really categorical, free-text fields (`Name`, `Ticket`), and a
  binary target (`Survived`) stored as an int.
- **No exact duplicate rows** in the raw file, but your cleaning
  function should still check for and remove any, since that's a
  general-purpose step your pipeline must support.

## Suggested ML Framing

`Survived` is a binary label, so this is a **classification** problem.
Good starter features: `Pclass`, `Sex` (encoded), `Age`, `Fare`, and the
engineered `FamilySize` (`SibSp + Parch + 1`).

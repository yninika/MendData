# MendData

A beginner-friendly **data cleaning library for pandas**. MendData follows one
simple order of work:

1. **Scan** the data for problems (missing values, duplicate rows, outliers).
2. **Fix** each problem with a strategy you choose.
3. **Score** the data quality before and after cleaning.
4. **Explain** every change in plain English.

It is built for students and beginner analysts working with tabular data, and
it is written with Object-Oriented Programming in mind: detectors find issues,
fixers resolve them, and `Issue` is the shared contract between the two.

> Course project of Group 4, Section DS2C.

## Installation

```bash
pip install menddata
```

Until the package is published, install it from the repository:

```bash
git clone https://github.com/yninika/MendData.git
cd MendData
pip install -e .
```

Requires Python 3.9 or newer. The only dependencies are `pandas` and `numpy`.

## Quick start

Methods return values and never print, so wrap them in `print()`.

```python
import pandas as pd
from MendData import CleaningSession, ImputeFixer

df = pd.read_csv("messy_data.csv")

session = CleaningSession(df)   # wraps a copy of your DataFrame
session.scan()                  # find issues, ranked by severity
session.fix_all()               # default fixers: median fill, drop duplicates, clip outliers
print(session.score())          # {'before': ..., 'after': ..., 'change': ...}
print(session.report())         # plain-English summary of changes
session.undo()                  # revert the last cleaning step
session.reset()                 # go back to the original data

clean_df = session.data         # a copy of the current data
```

Choose a strategy for each kind of issue:

```python
session.fix_all(fixers={"missing": ImputeFixer("mean")})
```

Your original DataFrame is never modified.

## Features

| # | Feature | What it does | Main classes |
|---|---------|--------------|--------------|
| 1 | Issue scanning | Detects missing values, duplicate rows and outliers (IQR or z-score). Each problem becomes an `Issue` with a severity from 0 to 1, ranked highest first. | `Issue`, `BaseDetector` and subclasses |
| 2 | Strategy-based fixing | Impute (mean, median, mode), drop, or clip, chosen per kind of issue, with sensible defaults. | `BaseFixer` and subclasses |
| 3 | Data quality score | Rates the data from 0 to 100 using completeness, uniqueness and validity (default weights 40/30/30), before and after cleaning. | `QualityScorer` |
| 4 | Plain-English audit log | Append-only record of what each step did, why, and how many rows or cells it affected. | `AuditLog` |
| 5 | Undo and step history | `undo()` reverts the last step, `reset()` returns to the original data. Keeps the last 20 steps by default. | `CleaningSession` |

## Using the pieces on their own

```python
from MendData import OutlierDetector, ClipFixer, QualityScorer

detector = OutlierDetector(method="zscore", threshold=3.0, min_severity=0.01)
issues = sorted(detector.detect(df), reverse=True)

for issue in issues:
    print(issue)                                   # plain-English description
    print(ClipFixer().explain(issue))
    df = ClipFixer().fix(df, issue)                # returns a new DataFrame

print(QualityScorer().breakdown(df))               # completeness, uniqueness, validity
```

## Class design

| Class | Role |
|-------|------|
| `Issue` | Immutable description of one problem (column, kind, count, severity, details) |
| `BaseDetector` (abstract) | `MissingValueDetector`, `DuplicateDetector`, `OutlierDetector` |
| `BaseFixer` (abstract) | `ImputeFixer`, `DropFixer`, `ClipFixer` |
| `QualityScorer` | Weighted 0-100 quality score |
| `AuditLog` | Append-only, exportable history |
| `CleaningSession` | Main entry point; owns the detectors, fixers, scorer and log |

```mermaid
classDiagram
    direction TB

    class Issue {
        +MISSING$
        +DUPLICATE$
        +OUTLIER$
        +KINDS$
        -_column
        -_kind
        -_count
        -_severity
        -_details
        +column
        +kind
        +count
        +severity
        +details
        +describe() str
        +__repr__() str
        +__str__() str
        +__eq__(other) bool
        +__hash__() int
        +__lt__(other) bool
    }

    class BaseDetector {
        <<abstract>>
        -_min_severity
        +min_severity
        +detect(data)* list
    }
    class MissingValueDetector {
        +detect(data) list
    }
    class DuplicateDetector {
        -_subset
        +subset
        +detect(data) list
    }
    class OutlierDetector {
        -_method
        -_threshold
        +method
        +threshold
        +detect(data) list
    }

    class BaseFixer {
        <<abstract>>
        +HANDLES$
        -_strategy
        +strategy
        +can_fix(issue) bool
        +fix(data, issue)* DataFrame
        +explain(issue)* str
    }
    class ImputeFixer {
        +fix(data, issue) DataFrame
        +explain(issue) str
    }
    class DropFixer {
        +fix(data, issue) DataFrame
        +explain(issue) str
    }
    class ClipFixer {
        +fix(data, issue) DataFrame
        +explain(issue) str
    }

    class QualityScorer {
        -_weights
        +weights
        +breakdown(data) dict
        +score(data) float
        +compare(before, after) dict
    }

    class AuditLog {
        -_entries
        +entries
        +record(step, reason, affected) None
        +export(path) str
        +__len__() int
    }

    class CleaningSession {
        -_data
        -_original
        -_history
        -_issues
        -_detectors
        -_fixers
        -_scorer
        -_log
        -_max_history
        +data
        +issues
        +scan() list
        +fix(issue, fixer) DataFrame
        +fix_all(fixers) DataFrame
        +score() dict
        +report() str
        +undo() DataFrame
        +reset() DataFrame
        +__repr__() str
    }

    BaseDetector <|-- MissingValueDetector
    BaseDetector <|-- DuplicateDetector
    BaseDetector <|-- OutlierDetector
    BaseFixer <|-- ImputeFixer
    BaseFixer <|-- DropFixer
    BaseFixer <|-- ClipFixer

    CleaningSession "1" *-- "1..*" BaseDetector : scans with
    CleaningSession "1" *-- "1..*" BaseFixer : fixes with
    CleaningSession "1" *-- "1" QualityScorer : scores with
    CleaningSession "1" *-- "1" AuditLog : records to
    CleaningSession "1" o-- "0..*" Issue : holds
    BaseDetector ..> Issue : creates
    BaseFixer ..> Issue : resolves
```

The UML class diagram is in [`docs/UML_class_diagram.mmd`](docs/UML_class_diagram.mmd)
(Mermaid). A full walkthrough is in [`demo.ipynb`](demo.ipynb).

## Project layout

```
MendData/
├── MendData/        the Python package
├── tests/           unit tests (pytest)
├── docs/            UML diagram and team contract
├── demo.ipynb       worked example
├── setup.py
└── requirements.txt
```

## Running the tests

```bash
pip install pytest
pytest
```

## Team

| Member | Module |
|--------|--------|
| Ana Lynica B. Ferolino | `issue.py`, `session.py`, `utils.py`, `__init__.py`, documentation |
| Joner D. Jusol | `detectors.py`, packaging |
| Angeline B. Coniendo | `fixers.py`, UML diagram |
| Janel P. Obrador | `scoring.py`, `audit.py` |

## License

MIT. See [`LICENSE`](LICENSE).
classDiagram
    direction TB

    


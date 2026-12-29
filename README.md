# Tabular ML Battling Arena

Reproducible experiments in tabular data, features, and models.

The arena uses public tabular datasets to test how different data science decisions such as a cleaning choice, feature-engineering method, or model change results under a defined evaluation protocol. The goal is to explain when a result holds, not just rank models. Credit score classification is the first case study, not a requirement of the shared code.

## Layout

- [`case_studies/credit_score/`](case_studies/credit_score/README.md): dataset notes, EDA, preprocessing, notebooks, and exploratory model comparisons.
- `src/tabular_arena/`: dataset-agnostic Python utilities. Shared split, evaluation, and run code will be extracted from working experiments rather than designed up front.
- `tests/`: small tests that do not require a dataset download.
- `data/` and `runs/`: ignored local inputs, generated datasets, and run artifacts.
- [`ROADMAP.md`](ROADMAP.md): research milestones and acceptance criteria.
- [`AGENTS.md`](AGENTS.md): experiment, verification, and commit rules.

## Development setup

Use Python 3.14 and Poetry. From the repository root:

```sh
poetry install
poetry run python -m unittest discover -v
poetry run pre-commit install
poetry run pre-commit run --all-files
```

Use `poetry.lock` rather than `requirements.txt`, which remains a legacy list. Poetry stays in place for the restructure; a possible uv migration will be tested separately. The Ruff hooks check Python files; exploratory notebooks are not autoformatted.

## First case study

See the [credit score runbook](case_studies/credit_score/README.md) for the data source, notebook order, and script commands. The existing notebooks and scripts are exploratory. There is not yet a validated, point-in-time-safe benchmark or a generic experiment runner.

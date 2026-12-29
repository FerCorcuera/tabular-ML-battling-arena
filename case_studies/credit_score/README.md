# Credit score classification

The source is the [Kaggle Credit Score Classification dataset](https://www.kaggle.com/datasets/parisrohan/credit-score-classification). The labeled data contains repeated customer-month observations. The existing notebooks map `Poor` to 1 and `Standard` or `Good` to 0; this is a binary credit score label, not an observed default outcome.

## Run the exploratory work

Set up Poetry from the repository root, then launch `poetry run jupyter lab`. Open notebooks in `case_studies/credit_score/notebooks/`:

1. `00_exploration.ipynb` inspects raw data and is optional. Its cells may display identifiers; do not save or share those outputs.
2. `01_data_cleaning.ipynb` downloads labeled data via KaggleHub and writes the ignored local artifact `data/df_cleaned.csv`. It uses `preprocessing.py` for parsing and credit-history filling. Data access can require Kaggle authorization.
3. The modeling, feature exploration, and clustering notebooks consume that CSV. The three notebooks moved from the old `experiments/` directory are alongside the rest in `notebooks/`.

The relocated notebooks retain their source cells but no saved outputs. Earlier Git revisions still contain the old outputs; this move does not remove them from history.

From the repository root, the original script experiments can also run against the cleaned CSV:

```sh
poetry run python -m case_studies.credit_score.experiments.Logistic_Regression
poetry run python -m case_studies.credit_score.experiments.comparing_models
```

## What to keep and what to revisit

Keep the existing EDA, candidate cleaning rules, and model comparisons as research material, not as a validated benchmark. The cleaning notebook learns from the entire panel and can use future observations; random row splits can share customers, and the boosted-tree notebook uses its reported test cohort for early stopping. The `04_xgb_modelling.ipynb` draft is unfinished. Do not run it as a benchmark.

## Workstreams

| Workstream | Question | First deliverable |
| --- | --- | --- |
| Baseline and production simulation | Can one pipeline be evaluated, saved, reloaded, and used to score new monthly batches? | XGBoost with a simple recipe and local batch scoring |
| Data and feature research | Does past-only customer-history imputation beat simple train-fitted imputation? | Compare both recipes with XGBoost fixed; then test whether the effect holds for logistic regression |
| Model research | Which complete pipeline works best under the same data and evaluation rules? | Compare logistic regression and XGBoost, then add a tabular foundation model at matched training sizes |
| Tooling research | What does each tool improve over a working local workflow? | Log and retrieve the same pipeline with tracking tools; test feature stores separately on as-of retrieval |

All four share the raw schema, customer-month key, feature availability rules, deterministic parsing, and run metadata. Research fits and evaluates candidate pipelines; scoring loads a frozen pipeline and applies its transforms without refitting. Dataset-specific code stays in this case study. Extract shared runner code only after a second dataset needs it. See the [arena roadmap](../../ROADMAP.md).

## Baseline protocol

- **Task:** At the close of month t, classify an existing customer's recorded score for month t as `Poor` or not `Poor`. Month-end feature availability is a working assumption, not a guarantee from the dataset publisher. This is not a forecast of next month's score. Leave `Credit_Mix` out of the initial recipe because its timing relative to the label is unknown; evaluate it separately later.
- **Labeled evaluation:** Start from raw `train.csv`. Fit on January–May, use June for validation, and use July–August as the fixed retrospective holdout. Those months were explored previously, so this is not a blind external test. Report average precision against prevalence, pooled and by month; also report ROC AUC and any threshold metrics using a threshold selected on June. Don't claim unseen-customer generalization from this split.
- **First recipe:** Reuse and validate row-local parsing and invalid-value rules. Use a small explicit feature list and simple numeric imputation and categorical encoding fitted on the training months only. Exclude target columns and personal identifiers from features; use the customer-month key for validation and scoring joins. Do not use full-panel interpolation, customer-history features, or the exploratory cleaned CSV in this first run.
- **Inference scope:** This stage saves the January–May evaluation model and verifies replay on labeled rows from `train.csv`. The separate January–August refit and scoring of the unlabeled September–December `test.csv` are deferred. This command does not read that file.
- **Done when:** The evaluation can be replayed locally; run metadata identifies the data, recipe, months, seed, and model configuration; tests verify split isolation, feature exclusions, and consistent predictions after artifact reload. Tracking services, feature stores, and alternative estimators are not required.

## Run the XGBoost baseline

From the repository root, pass the raw, labeled Kaggle version 1 CSV and a new output directory:

```sh
poetry run python -m case_studies.credit_score.baseline /path/to/train.csv runs/credit_score/xgb-baseline-v1
poetry run python -m unittest discover -v
```

The run writes `model.pkl` (row-local parser, fitted preprocessing, and XGBoost), `metrics.json` (train, June validation, pooled holdout, and each holdout month), and `run.json` (data hash, feature list, model settings, code and dependency versions, and post-parsing missingness). It does not save raw rows or customer-level predictions. Load the pickle only if you trust its source, from the repository root with the matching Poetry environment.

The baseline strips numeric sentinel suffixes, parses credit history into years, treats ages outside 18–120 and negative or noninteger loan counts as missing, and treats the known categorical sentinels as missing. The age range is a baseline data-quality policy, not proof that every masked record was erroneous. Median imputation and one-hot categories are learned on January–May. There is no model tuning; the classification threshold maximizes F1 on June only. The feature list, split, and model settings are in Python, not a separate configuration file.

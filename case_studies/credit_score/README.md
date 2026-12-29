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

The first new experiment should compare simple preprocessing with point-in-time-safe customer-history features on later months. Use a separate validation cohort for model selection and an untouched test cohort. Evaluate unseen customers separately if they are part of the intended population. See the [arena roadmap](../../ROADMAP.md).

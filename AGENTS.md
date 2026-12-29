# Repository instructions

Tabular ML Battling Arena tests reproducible data, feature, and model choices on public tabular datasets. Credit scoring is the first case study, not the template every dataset must copy.

## Where changes go

- Put dataset-specific schemas, transformations, notebooks, experiment definitions, and interpretation in `case_studies/<study>/`.
- Keep `src/tabular_arena/` dataset-agnostic. Extract shared code from working experiments and validate it on a second dataset before broadening the interface.
- Use tiny synthetic fixtures in tests. Keep downloaded data, run artifacts, credentials, and sensitive or row-level notebook outputs out of Git. Clear notebook outputs before sharing a notebook that displays customer records.
- Use Python 3.14 and Poetry with the checked-in lockfile until a separately verified dependency migration is approved.

## Experiment rules

- State the research question, target, prediction timestamp or horizon, evaluation population, and metric before running the comparison. Record dataset version, feature recipe, split boundaries, seeds, model settings, and tuning budget.
- Split before fitting learned preprocessing. Keep labels and information unavailable at prediction time out of features, including future rows from the same entity. For panels, distinguish later observations of existing entities from unseen entities.
- Use validation for model selection, early stopping, calibration, and threshold selection. Keep the final test set untouched until decisions are fixed. Compare models on the same splits and report the baseline and limitations.
- Label exploratory results as such; do not report them as benchmark evidence.

## Verification and Git

- Keep `main` runnable. Use a short-lived branch for each logical change and avoid combining toolchain migration with research or layout changes.
- Run `poetry run python -m unittest discover -v` and the relevant pre-commit hooks before handing off. Say what was verified and what was not.
- Do not stage, commit, push, or rewrite history without explicit approval. Make one logical change per commit and record the checks performed.
- Agent-made commits require a verifiable signature from an authorized agent signing identity. If one is unavailable, leave the work uncommitted. Never use someone else's key or substitute an unsigned commit. Include `Assisted-by: Hermes Agent` for attribution; the trailer does not replace the signature.

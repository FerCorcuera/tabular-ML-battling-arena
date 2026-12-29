# Roadmap

## 1. Establish the arena

Name the project, document experiment and Git rules, put existing credit work in its own case study, and make the development hooks work. Preserve the notebook source and identify exploratory results and unfinished work. Keep the Poetry dependency baseline unchanged.

Exit criteria: the relocated study resolves its data paths from the repository root and notebook directory, the package builds, and the cleaning tests and hooks pass.

## 2. Build a trustworthy credit baseline

Define whether the task scores later observations of existing customers, unseen customers, or both. State the label and when inputs are available. Split raw customer-month rows before learned preprocessing; use only as-of data for customer-history features. Compare a dummy classifier, scaled logistic regression, and one tree model, and choose any early stopping or threshold on validation only. Report average precision against prevalence, ROC AUC, and threshold metrics. Fix the KS calculation before reporting it.

Exit criteria: a baseline can be run from a clean environment with documented data provenance and configuration, with tests for label exclusion, time boundaries, and split isolation. Report held-out results separately from validation.

## 3. Prove the workflow on another public dataset

Extract the split, evaluation, and run-recording code that the credit baseline actually uses. Run the same workflow on a second public tabular dataset without credit-specific imports. Capture dataset version, configuration, seed, split details, and measures of both quality and compute cost.

Exit criteria: adding a second case study does not require copying the runner or embedding credit assumptions in shared code.

## 4. Run controlled comparisons

- Compare simple missing-value handling with as-of customer-history imputation, missingness indicators, and invalid-value policies.
- Evaluate one-hot encoding, target encoding, and native categorical handling under a common split protocol.
- Compare a tabular foundation model with XGBoost over multiple training sizes and datasets. State compute and tuning budgets, report paired results on the same splits, and record when a model cannot run under the chosen constraints.
- Explore feature selection, calibration, scorecards, and drift when they address a specific research question. Add regression only after the classification workflow works across datasets.

## Separate tooling track

Evaluate uv in a dedicated branch. Hold the Python version and dependency constraints fixed initially. Adopt it only after a clean locked sync, passing tests, and baseline parity with Poetry; then keep one supported dependency workflow. Add external tracking or deployment tooling only when a concrete experiment needs it.

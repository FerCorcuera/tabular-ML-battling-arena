# Roadmap

## 1. Establish the arena

Name the project, document experiment and Git rules, put existing credit work in its own case study, and make the development hooks work. Preserve the notebook source and identify exploratory results and unfinished work. Keep the Poetry dependency baseline unchanged.

Exit criteria: the relocated study resolves its data paths from the repository root and notebook directory, the package builds, and the cleaning tests and hooks pass.

## 2. Build a trustworthy credit baseline

Build one complete XGBoost pipeline before adding alternative models or preprocessing recipes. Start from raw `train.csv`, reuse deterministic cleaning rules, fit a simple preprocessing recipe on January–May, and evaluate on later labeled months. Use positive prevalence as the average-precision reference. Save and replay the evaluation model before starting a separate production simulation on unlabeled batches. See the [credit workstreams and protocol](case_studies/credit_score/README.md#baseline-protocol).

Evaluation exit criteria: the baseline runs with documented data and configuration. Tests cover label exclusion, time boundaries, fitted preprocessing isolation, and artifact reload. Report labeled holdout metrics separately from validation. A follow-up production simulation will refit the frozen recipe and score the unlabeled file; it will not report accuracy without labels.

## 3. Prove the workflow on another public dataset

Extract the split, evaluation, and run-recording code that the credit baseline actually uses. Run the same workflow on a second public tabular dataset without credit-specific imports. Capture dataset version, configuration, seed, split details, and measures of both quality and compute cost.

Exit criteria: adding a second case study does not require copying the runner or embedding credit assumptions in shared code.

## 4. Run controlled comparisons

- On the credit baseline, change one preprocessing decision at a time. Start with simple imputation versus as-of customer-history imputation, holding XGBoost fixed. Then add scaled logistic regression to test whether the difference depends on the estimator.
- Evaluate one-hot encoding, target encoding, and native categorical handling under a common split protocol.
- Compare a tabular foundation model with XGBoost over multiple training sizes and datasets. State compute and tuning budgets, report paired results on the same splits, and record when a model cannot run under the chosen constraints.
- Explore feature selection, calibration, scorecards, and drift when they address a specific research question. Add regression only after the classification workflow works across datasets.

## Separate tooling track

Evaluate uv in a dedicated branch. Hold the Python version and dependency constraints fixed initially. Adopt it only after a clean locked sync, passing tests, and baseline parity with Poetry; then keep one supported dependency workflow. Compare tracking tools only after local artifact replay works. Evaluate a feature store against a local implementation on a defined point-in-time retrieval task, not as a prerequisite for the baseline.

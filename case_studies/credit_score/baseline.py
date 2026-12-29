"""Train and evaluate the first credit baseline from the labeled CSV only."""

import argparse
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import platform
import subprocess

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from xgboost import XGBClassifier

from .preprocessing import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    prepare_features,
)

TRAIN_MONTHS = ("January", "February", "March", "April", "May")
VALIDATION_MONTH = "June"
HOLDOUT_MONTHS = ("July", "August")
MONTHS = (*TRAIN_MONTHS, VALIDATION_MONTH, *HOLDOUT_MONTHS)
TARGET = "Credit_Score"
KEY = ("Customer_ID", "Month")
MODEL_PARAMS = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "n_estimators": 100,
    "max_depth": 4,
    "learning_rate": 0.1,
    "random_state": 42,
    "n_jobs": 1,
}


def validate_labeled_rows(rows):
    required = set((*KEY, TARGET, *FEATURES))
    if missing := required.difference(rows.columns):
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if rows[list(KEY)].isna().any().any():
        raise ValueError("Missing customer-month key")
    if rows.duplicated(list(KEY)).any():
        raise ValueError("Found duplicate customer-month keys")
    if not rows[TARGET].isin(["Poor", "Standard", "Good"]).all():
        raise ValueError("Credit_Score must be Poor, Standard, or Good")
    if set(rows["Month"]) != set(MONTHS):
        raise ValueError("Expected the labeled January–August months only")
    if rows[TARGET].eq("Poor").groupby(rows["Month"]).nunique().ne(2).any():
        raise ValueError("Each month must contain both binary classes")


def make_pipeline():
    categorical = Pipeline(
        [
            ("missing", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return Pipeline(
        [
            ("parse", FunctionTransformer(prepare_features)),
            (
                "preprocess",
                ColumnTransformer(
                    [
                        (
                            "numeric",
                            SimpleImputer(strategy="median", keep_empty_features=True),
                            list(NUMERIC_FEATURES),
                        ),
                        ("categorical", categorical, list(CATEGORICAL_FEATURES)),
                    ]
                ),
            ),
            ("model", XGBClassifier(**MODEL_PARAMS)),
        ]
    )


def evaluate(target, probs, threshold):
    predicted = probs >= threshold
    return {
        "rows": len(target),
        "positives": int(target.sum()),
        "prevalence": float(target.mean()),
        "average_precision": average_precision_score(target, probs),
        "roc_auc": roc_auc_score(target, probs),
        "precision": precision_score(target, predicted, zero_division=0),
        "recall": recall_score(target, predicted, zero_division=0),
        "f1": f1_score(target, predicted, zero_division=0),
    }


def run_baseline(input_path, output_dir):
    if output_dir.exists():
        raise FileExistsError(f"Run directory already exists: {output_dir}")
    required = set((*KEY, TARGET, *FEATURES))
    rows = pd.read_csv(input_path, usecols=lambda name: name in required, dtype=str)
    validate_labeled_rows(rows)
    month = rows["Month"]
    x = rows.loc[:, list(FEATURES)]
    y = rows[TARGET].eq("Poor").astype(int)
    train = month.isin(TRAIN_MONTHS)
    validation = month.eq(VALIDATION_MONTH)
    holdout = month.isin(HOLDOUT_MONTHS)
    pipeline = make_pipeline().fit(x.loc[train], y.loc[train])
    validation_probs = pipeline.predict_proba(x.loc[validation])[:, 1]
    precision, recall, thresholds = precision_recall_curve(
        y.loc[validation], validation_probs
    )
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    threshold = float(thresholds[np.argmax(f1)])
    holdout_probs = pipeline.predict_proba(x.loc[holdout])[:, 1]
    report = {
        "threshold": threshold,
        "threshold_rule": "Maximize June F1; use lowest threshold if tied",
        "train": evaluate(
            y.loc[train], pipeline.predict_proba(x.loc[train])[:, 1], threshold
        ),
        "validation": evaluate(y.loc[validation], validation_probs, threshold),
        "holdout": evaluate(y.loc[holdout], holdout_probs, threshold),
        "holdout_by_month": {
            name: evaluate(
                y.loc[month.eq(name)],
                holdout_probs[month.loc[holdout].eq(name)],
                threshold,
            )
            for name in HOLDOUT_MONTHS
        },
    }
    with input_path.open("rb") as source:
        fingerprint = file_digest(source, "sha256").hexdigest()
    repo = Path(__file__).resolve().parents[2]
    git = ["git", "-C", str(repo)]
    revision = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    status = subprocess.run(
        [*git, "--no-optional-locks", "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    parsed = pipeline.named_steps["parse"].transform(x)
    code_sha256 = {}
    for name in ("baseline.py", "preprocessing.py"):
        with Path(__file__).with_name(name).open("rb") as source:
            code_sha256[name] = file_digest(source, "sha256").hexdigest()
    metadata = {
        "model_role": "evaluation model, fitted on January–May only",
        "input": {"name": input_path.name, "sha256": fingerprint},
        "git_head": revision.stdout.strip() if revision.returncode == 0 else None,
        "git_dirty": bool(status.stdout) if status.returncode == 0 else None,
        "code_sha256": code_sha256,
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("numpy", "pandas", "scikit-learn", "xgboost")
        },
        "target": "Poor vs. Standard or Good",
        "months": {
            "train": TRAIN_MONTHS,
            "validation": [VALIDATION_MONTH],
            "holdout": HOLDOUT_MONTHS,
        },
        "features": FEATURES,
        "excluded_csv_columns": sorted(
            set(pd.read_csv(input_path, nrows=0)) - required
        ),
        "raw_key_columns_not_used_as_features": KEY,
        "xgboost": MODEL_PARAMS,
        "missing_after_parsing": {
            split: parsed.loc[mask].isna().sum().to_dict()
            for split, mask in (
                ("train", train),
                ("validation", validation),
                ("holdout", holdout),
            )
        },
    }
    artifact = pickle.dumps(pipeline, protocol=pickle.HIGHEST_PROTOCOL)
    reloaded_probs = pickle.loads(artifact).predict_proba(x.loc[holdout])[:, 1]
    np.testing.assert_array_equal(reloaded_probs, holdout_probs)
    output_dir.mkdir(parents=True)
    (output_dir / "model.pkl").write_bytes(artifact)
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (output_dir / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_csv", type=Path, help="Raw labeled Kaggle train.csv")
    parser.add_argument("output_dir", type=Path, help="New directory for run artifacts")
    args = parser.parse_args()
    print(json.dumps(run_baseline(args.train_csv, args.output_dir), indent=2))


if __name__ == "__main__":
    main()

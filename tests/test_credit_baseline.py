import json
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from case_studies.credit_score import baseline, preprocessing


class CreditBaselineTests(unittest.TestCase):
    @staticmethod
    def raw_rows():
        rows = []
        for month in baseline.MONTHS:
            for customer in range(6):
                row = dict.fromkeys(preprocessing.NUMERIC_FEATURES, "10")
                row.update(
                    {
                        "Customer_ID": f"synthetic-{customer}",
                        "Month": month,
                        "Credit_Score": "Poor" if customer < 2 else "Standard",
                        "Age": "30_" if month in baseline.TRAIN_MONTHS else "90_",
                        "Interest_Rate": str(8 + 4 * (customer < 2)),
                        "Credit_History_Age": "2 Years and 6 Months",
                        "Occupation": "Engineer",
                        "Payment_Behaviour": "Low_spent_Small_value_payments",
                        "Credit_Mix": "Not a feature",
                        "Credit_Score_binomial": 999,
                    }
                )
                rows.append(row)
        return pd.DataFrame(rows)

    def test_row_local_parsing_excludes_targets_keys_and_unapproved_fields(self):
        rows = self.raw_rows().iloc[:3].copy()
        rows.loc[rows.index[1], ["Age", "Num_of_Loan", "Payment_Behaviour"]] = [
            "-500",
            "-1_",
            "!@9#%8",
        ]
        rows.loc[rows.index[2], "Age"] = "_"
        prepared = preprocessing.prepare_features(rows)
        self.assertEqual(tuple(prepared), preprocessing.FEATURES)
        self.assertEqual(prepared["Age"].iloc[0], 30)
        self.assertEqual(prepared["Credit_History_Age"].iloc[0], 2.5)
        self.assertTrue(prepared["Age"].iloc[1:].isna().all())
        self.assertTrue(pd.isna(prepared["Num_of_Loan"].iloc[1]))
        self.assertTrue(pd.isna(prepared["Payment_Behaviour"].iloc[1]))

    def test_rejects_duplicate_customer_month_and_unknown_label(self):
        rows = self.raw_rows()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            baseline.validate_labeled_rows(pd.concat([rows, rows.iloc[:1]]))
        rows.loc[0, "Credit_Score"] = "Unknown"
        with self.assertRaisesRegex(ValueError, "Credit_Score"):
            baseline.validate_labeled_rows(rows)

    def test_run_fits_preprocessing_only_on_train_and_reloads_model(self):
        rows = self.raw_rows()
        with TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "train.csv"
            output = Path(tmp) / "run"
            rows.to_csv(input_path, index=False)
            baseline.run_baseline(input_path, output)
            report = json.loads((output / "metrics.json").read_text())
            self.assertEqual(report["train"]["rows"], 30)
            self.assertEqual(report["validation"]["rows"], 6)
            self.assertEqual(report["holdout"]["rows"], 12)
            self.assertEqual(set(report["holdout_by_month"]), {"July", "August"})
            self.assertAlmostEqual(report["holdout"]["prevalence"], 1 / 3)
            with (output / "model.pkl").open("rb") as f:
                model = pickle.load(f)
            numeric = model.named_steps["preprocess"].named_transformers_["numeric"]
            self.assertEqual(numeric.statistics_[0], 30)
            holdout = rows[rows["Month"].isin(baseline.HOLDOUT_MONTHS)].drop(
                columns=["Credit_Score", "Credit_Score_binomial"]
            )
            probs = model.predict_proba(holdout)[:, 1]
            self.assertEqual(len(probs), 12)
            self.assertTrue(np.isfinite(probs).all())
            with self.assertRaises(FileExistsError):
                baseline.run_baseline(input_path, output)

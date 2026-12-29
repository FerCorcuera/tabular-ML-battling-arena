import pandas as pd
import numpy as np

NUMERIC_FEATURES = (
    "Age",
    "Annual_Income",
    "Monthly_Inhand_Salary",
    "Interest_Rate",
    "Num_of_Loan",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
    "Credit_History_Age",
    "Total_EMI_per_month",
)
CATEGORICAL_FEATURES = ("Occupation", "Payment_Behaviour")
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def prepare_features(rows):
    """Select approved raw fields and parse each row without dataset statistics."""
    features = rows.loc[:, list(FEATURES)].copy()
    for name in NUMERIC_FEATURES:
        raw = features[name].astype("string").str.strip()
        if name == "Credit_History_Age":
            values = raw.where(raw.str.fullmatch(r"\d+ Years and \d+ Months"))
            values = values.map(clean_credit_history)
        else:
            values = pd.to_numeric(raw.str.rstrip("_"), errors="coerce")
        values = values.astype(float).replace([np.inf, -np.inf], np.nan)
        if name == "Age":
            values = values.where(values.between(18, 120) & (values % 1 == 0))
        elif name == "Num_of_Loan":
            values = values.where((values >= 0) & (values % 1 == 0))
        elif name == "Credit_Utilization_Ratio":
            values = values.where(values.between(0, 100))
        else:
            values = values.where(values >= 0)
        features[name] = values
    for name in CATEGORICAL_FEATURES:
        values = features[name].astype("string").str.strip()
        values = values.mask(values.str.fullmatch(r"_*|!@9#%8", na=False))
        features[name] = values.astype(object).where(values.notna(), np.nan)
    return features


def cleaning_int_variables(feature, char="_", new_char="", new_type=float):
    new_feature = feature.str.replace(char, new_char)
    return new_feature.astype(new_type)


def clean_credit_history(credit_history: pd.Series):
    if pd.isna(credit_history):
        return np.nan

    try:
        parts = credit_history.split()
        years = int(parts[0])
        months = int(parts[3])

        return years + months / 12

    except (AttributeError, IndexError, TypeError, ValueError):
        return np.nan


def clean_type_of_loan(type_of_loan: pd.Series):
    if pd.isna(type_of_loan):
        return []

    return [loan.strip() for loan in type_of_loan.replace("and", "").split(",")]


def fill_credit_age(customer_history: pd.Series):
    customer_history = customer_history.copy()
    step = 1 / 12

    first_valid = customer_history.first_valid_index()

    if first_valid is not None:
        first_pos = customer_history.index.get_loc(first_valid)

        for i in range(first_pos - 1, -1, -1):
            customer_history.iloc[i] = customer_history.iloc[i + 1] - step

    previous_value = None

    for index, value in enumerate(customer_history):
        if not pd.isna(value):
            previous_value = value

        else:
            if previous_value is not None:
                customer_history.iloc[index] = previous_value + 1 / 12
                previous_value = customer_history.iloc[index]

    return customer_history

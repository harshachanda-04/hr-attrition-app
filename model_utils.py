"""Shared feature engineering and pipeline definition for HR attrition prediction."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DROP_COLS = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
NOISE_RATE_COLS = ["DailyRate", "HourlyRate", "MonthlyRate"]
# Discrete integers with non-monotonic attrition patterns benefit from one-hot encoding.
OHE_EXTRA_COLS = ["StockOptionLevel", "JobLevel", "JobSatisfaction"]


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create leak-free domain features and drop synthetic noise rate columns."""
    d = frame.copy()
    d["MeanSatisfaction"] = (
        d["JobSatisfaction"]
        + d["EnvironmentSatisfaction"]
        + d["RelationshipSatisfaction"]
        + d["WorkLifeBalance"]
    ) / 4.0
    d["IncomePerYearExp"] = d["MonthlyIncome"] / (d["TotalWorkingYears"] + 1.0)
    d["IncomePerAge"] = d["MonthlyIncome"] / d["Age"].clip(lower=1)
    d["IncomePerJobLevel"] = d["MonthlyIncome"] / d["JobLevel"].clip(lower=1)
    d["TenureRatio"] = d["YearsAtCompany"] / (d["TotalWorkingYears"] + 1.0)
    d["RoleTenureRatio"] = d["YearsInCurrentRole"] / (d["YearsAtCompany"] + 1.0)
    d["ManagerTenureRatio"] = d["YearsWithCurrManager"] / (d["YearsAtCompany"] + 1.0)
    d["PromotionGapRatio"] = d["YearsSinceLastPromotion"] / (d["YearsAtCompany"] + 1.0)
    d["YearsPerCompany"] = d["TotalWorkingYears"] / (d["NumCompaniesWorked"] + 1.0)
    d["CareerStartAge"] = d["Age"] - d["TotalWorkingYears"]
    d["LowSatCount"] = (
        (d["JobSatisfaction"] == 1).astype(int)
        + (d["EnvironmentSatisfaction"] == 1).astype(int)
        + (d["RelationshipSatisfaction"] == 1).astype(int)
        + (d["WorkLifeBalance"] == 1).astype(int)
    )
    overtime_bin = (d["OverTime"] == "Yes").astype(int)
    d["OverTime_x_LowSat"] = overtime_bin * (5.0 - d["MeanSatisfaction"])
    d["OverTime_x_Distance"] = overtime_bin * d["DistanceFromHome"]
    d["LogMonthlyIncome"] = np.log1p(d["MonthlyIncome"].clip(lower=0))
    d["LogDistance"] = np.log1p(d["DistanceFromHome"].clip(lower=0))
    return d.drop(columns=[c for c in NOISE_RATE_COLS if c in d.columns])


def build_pipeline(sample_X: pd.DataFrame, C: float = 0.4) -> Pipeline:
    """Build the full preprocessing + regularized logistic regression pipeline."""
    transformed = add_features(sample_X)
    cat_cols = [
        c for c in transformed.columns
        if transformed[c].dtype.kind not in "iuf" or c in OHE_EXTRA_COLS
    ]
    num_cols = [c for c in transformed.columns if c not in cat_cols]
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )
    return Pipeline(
        [
            ("fe", FunctionTransformer(add_features, validate=False)),
            ("pre", pre),
            ("clf", LogisticRegression(C=C, max_iter=2000, random_state=42)),
        ]
    )

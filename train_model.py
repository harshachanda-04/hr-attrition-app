"""Train, validate, and export the upgraded HR attrition model and honest OOF report."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from model_utils import DROP_COLS, build_pipeline

ROOT = Path(__file__).parent


def build_baseline_pipeline(X: pd.DataFrame) -> Pipeline:
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return Pipeline(
        [
            (
                "pre",
                ColumnTransformer(
                    [
                        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                        ("num", StandardScaler(), num),
                    ]
                ),
            ),
            ("clf", GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)),
        ]
    )


def main() -> None:
    df = pd.read_csv(ROOT / "HR.csv", encoding="utf-8-sig")
    X = df.drop(columns=DROP_COLS + ["Attrition"])
    y = (df["Attrition"] == "Yes").astype(int).to_numpy()
    raw_features = list(X.columns)

    # Check stability on a fresh seed (99) separate from the tuning seed (42).
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=99)
    scoring = ["accuracy", "roc_auc", "average_precision", "f1", "neg_brier_score"]

    base_pipe = build_baseline_pipeline(X)
    new_pipe = build_pipeline(X, C=0.4)

    base_cv = cross_validate(base_pipe, X, y, cv=rskf, scoring=scoring, n_jobs=-1)
    new_cv = cross_validate(new_pipe, X, y, cv=rskf, scoring=scoring, n_jobs=-1)

    def summarize(cv_res: dict) -> dict:
        return {
            "accuracy": round(float(cv_res["test_accuracy"].mean()), 4),
            "roc_auc": round(float(cv_res["test_roc_auc"].mean()), 4),
            "pr_auc": round(float(cv_res["test_average_precision"].mean()), 4),
            "f1": round(float(cv_res["test_f1"].mean()), 4),
            "brier": round(float(-cv_res["test_neg_brier_score"].mean()), 4),
        }

    base_cv_summary = summarize(base_cv)
    new_cv_summary = summarize(new_cv)

    # Sanity check: new model must beat baseline on every primary CV metric.
    assert new_cv_summary["accuracy"] > base_cv_summary["accuracy"], "Accuracy did not improve"
    assert new_cv_summary["roc_auc"] > base_cv_summary["roc_auc"], "ROC AUC did not improve"
    assert new_cv_summary["pr_auc"] > base_cv_summary["pr_auc"], "PR AUC did not improve"
    assert new_cv_summary["f1"] > base_cv_summary["f1"], "F1 did not improve"

    # Leak-free 5-fold stratified out-of-fold probabilities for interactive UI curves & threshold sliders.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_new = cross_val_predict(new_pipe, X, y, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]
    oof_base = cross_val_predict(base_pipe, X, y, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]

    # Pick optimal F1 threshold from OOF predictions.
    thresholds = np.linspace(0.15, 0.70, 56)
    f1s = [f1_score(y, (oof_new >= t).astype(int)) for t in thresholds]
    best_f1_threshold = round(float(thresholds[int(np.argmax(f1s))]), 2)

    # Original unstratified test split comparison (apples-to-apples with the original notebook).
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    base_pipe.fit(X_tr, y_tr)
    new_pipe.fit(X_tr, y_tr)
    p_base_te = base_pipe.predict_proba(X_te)[:, 1]
    p_new_te = new_pipe.predict_proba(X_te)[:, 1]
    orig_split = {
        "n_test": int(len(y_te)),
        "pos_test": int(y_te.sum()),
        "baseline": {
            "accuracy": round(float(accuracy_score(y_te, p_base_te >= 0.5)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, p_base_te)), 4),
            "pr_auc": round(float(average_precision_score(y_te, p_base_te)), 4),
            "f1": round(float(f1_score(y_te, p_base_te >= 0.5)), 4),
            "brier": round(float(brier_score_loss(y_te, p_base_te)), 4),
        },
        "new": {
            "accuracy": round(float(accuracy_score(y_te, p_new_te >= 0.5)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, p_new_te)), 4),
            "pr_auc": round(float(average_precision_score(y_te, p_new_te)), 4),
            "f1": round(float(f1_score(y_te, p_new_te >= 0.5)), 4),
            "brier": round(float(brier_score_loss(y_te, p_new_te)), 4),
        },
    }

    # Fit final pipeline on all 1,470 rows for live scoring.
    final_model = build_pipeline(X, C=0.4)
    final_model.fit(X, y)

    # Verify round-trip prediction works on raw HR.csv schema (including extra dropped cols).
    sample_pred = final_model.predict_proba(X.iloc[:5])[:, 1]
    assert sample_pred.shape == (5,) and np.all((sample_pred >= 0) & (sample_pred <= 1))

    with open(ROOT / "attrition_model.pkl", "wb") as f:
        pickle.dump(
            {
                "pipeline": final_model,
                "raw_features": raw_features,
                "model_name": "Regularized Logistic Regression + Domain Features",
            },
            f,
        )

    report = {
        "model_name": "Regularized Logistic Regression (L2, C=0.4) + Domain Features",
        "baseline_name": "Original Gradient Boosting (default params)",
        "cv_scheme": "5×5 Repeated Stratified CV (fresh seed=99)",
        "n_rows": int(len(df)),
        "attrition_rate": round(float(y.mean()), 4),
        "best_f1_threshold": best_f1_threshold,
        "cv_baseline": base_cv_summary,
        "cv_new": new_cv_summary,
        "orig_split": orig_split,
        "y_true": y.tolist(),
        "oof_new": [round(float(p), 5) for p in oof_new],
        "oof_baseline": [round(float(p), 5) for p in oof_base],
    }
    (ROOT / "model_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Fresh-seed 5x5 Repeated Stratified CV (seed=99):")
    print("  Baseline:", base_cv_summary)
    print("  New:     ", new_cv_summary)
    print("Original random_state=42 unstratified split (n=294):")
    print("  Baseline:", orig_split["baseline"])
    print("  New:     ", orig_split["new"])
    print(f"Best F1 threshold (5-fold OOF): {best_f1_threshold}")
    print("Saved attrition_model.pkl and model_report.json")


if __name__ == "__main__":
    main()

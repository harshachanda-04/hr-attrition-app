"""HR Attrition Predictor — upgraded model accuracy and native Streamlit UI."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

st.set_page_config(
    page_title="HR attrition predictor",
    page_icon=":material/analytics:",
    layout="wide",
)

ROOT = Path(__file__).parent

SATISFACTION_LABELS = {1: "1 · Low", 2: "2 · Medium", 3: "3 · High", 4: "4 · Very high"}
EDUCATION_LABELS = {
    1: "1 · Below college",
    2: "2 · College",
    3: "3 · Bachelor",
    4: "4 · Master",
    5: "5 · Doctor",
}
INVOLVEMENT_LABELS = {1: "1 · Low", 2: "2 · Moderate", 3: "3 · High", 4: "4 · Very high"}
WLB_LABELS = {1: "1 · Bad", 2: "2 · Good", 3: "3 · Better", 4: "4 · Best"}
PERF_LABELS = {3: "3 · Excellent", 4: "4 · Outstanding"}
STOCK_LABELS = {0: "0 · None", 1: "1 · Low", 2: "2 · Mid", 3: "3 · High"}
TRAVEL_LABELS = {
    "Non-Travel": "No travel",
    "Travel_Rarely": "Rarely",
    "Travel_Frequently": "Frequently",
}

FIELD_GROUPS = {
    ":material/person: Personal": [
        "Age",
        "Gender",
        "MaritalStatus",
        "Education",
        "EducationField",
        "DistanceFromHome",
    ],
    ":material/work: Job & schedule": [
        "Department",
        "JobRole",
        "JobLevel",
        "BusinessTravel",
        "OverTime",
    ],
    ":material/payments: Compensation": [
        "MonthlyIncome",
        "PercentSalaryHike",
        "StockOptionLevel",
        "DailyRate",
        "HourlyRate",
        "MonthlyRate",
    ],
    ":material/sentiment_satisfied: Satisfaction": [
        "JobSatisfaction",
        "EnvironmentSatisfaction",
        "RelationshipSatisfaction",
        "WorkLifeBalance",
        "JobInvolvement",
        "PerformanceRating",
    ],
    ":material/history: Tenure & history": [
        "TotalWorkingYears",
        "NumCompaniesWorked",
        "YearsAtCompany",
        "YearsInCurrentRole",
        "YearsWithCurrManager",
        "YearsSinceLastPromotion",
        "TrainingTimesLastYear",
    ],
}

FEATURE_LABELS = {
    "Age": "Age (years)",
    "DistanceFromHome": "Distance from home (mi)",
    "Education": "Education level",
    "EducationField": "Education field",
    "EnvironmentSatisfaction": "Environment satisfaction",
    "JobInvolvement": "Job involvement",
    "JobLevel": "Job level",
    "JobRole": "Job role",
    "JobSatisfaction": "Job satisfaction",
    "MaritalStatus": "Marital status",
    "MonthlyIncome": "Monthly income ($)",
    "MonthlyRate": "Monthly rate (unused)",
    "DailyRate": "Daily rate (unused)",
    "HourlyRate": "Hourly rate (unused)",
    "NumCompaniesWorked": "Prior companies worked",
    "OverTime": "Overtime",
    "PercentSalaryHike": "Last salary hike (%)",
    "PerformanceRating": "Performance rating",
    "RelationshipSatisfaction": "Relationship satisfaction",
    "StockOptionLevel": "Stock option level",
    "TotalWorkingYears": "Total working years",
    "TrainingTimesLastYear": "Trainings last year",
    "WorkLifeBalance": "Work–life balance",
    "YearsAtCompany": "Years at company",
    "YearsInCurrentRole": "Years in current role",
    "YearsSinceLastPromotion": "Years since promotion",
    "YearsWithCurrManager": "Years with current manager",
    "BusinessTravel": "Business travel",
}


@st.cache_resource
def load_model_bundle() -> dict:
    with open(ROOT / "attrition_model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "HR.csv", encoding="utf-8-sig")


@st.cache_data
def load_report() -> dict:
    return json.loads((ROOT / "model_report.json").read_text(encoding="utf-8"))


def pretty_feature_name(raw_name: str) -> str:
    clean = raw_name.split("__", 1)[-1]
    replacements = {
        "OverTime_Yes": "Overtime = Yes",
        "OverTime_No": "Overtime = No",
        "OverTime_x_LowSat": "Overtime × low satisfaction",
        "OverTime_x_Distance": "Overtime × distance",
        "MeanSatisfaction": "Mean satisfaction",
        "LowSatCount": "Low-satisfaction count",
        "IncomePerYearExp": "Income per year of experience",
        "IncomePerAge": "Income per year of age",
        "IncomePerJobLevel": "Income per job level",
        "TenureRatio": "Tenure / total experience",
        "RoleTenureRatio": "Role tenure / company tenure",
        "ManagerTenureRatio": "Manager tenure / company tenure",
        "PromotionGapRatio": "Promotion gap / company tenure",
        "YearsPerCompany": "Avg years per company",
        "CareerStartAge": "Estimated career start age",
        "LogMonthlyIncome": "Log monthly income",
        "LogDistance": "Log commute distance",
    }
    if clean in replacements:
        return replacements[clean]
    if "_" in clean:
        col, val = clean.split("_", 1)
        return f"{FEATURE_LABELS.get(col, col)} = {val}"
    return FEATURE_LABELS.get(clean, clean)


def predict_proba(pipeline, features: list[str], frame: pd.DataFrame) -> np.ndarray:
    return pipeline.predict_proba(frame[features])[:, 1]


def explain_row(pipeline, row_df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Exact log-odds contribution of each transformed feature for the logistic model."""
    fe = pipeline.named_steps["fe"]
    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]
    transformed = pre.transform(fe.transform(row_df))[0]
    contrib = transformed * clf.coef_[0]
    names = [pretty_feature_name(n) for n in pre.get_feature_names_out()]
    s = pd.Series(contrib, index=names)
    top = s.reindex(s.abs().nlargest(top_n).index).sort_values()
    return pd.DataFrame(
        {
            "factor": top.index.tolist(),
            "increases_risk": [round(float(v), 3) if v > 0 else 0.0 for v in top.values],
            "reduces_risk": [round(float(v), 3) if v < 0 else 0.0 for v in top.values],
            "impact": [round(float(v), 3) for v in top.values],
        }
    )


def risk_tier(prob: float, threshold: float) -> tuple[str, str, str]:
    """Return (label, badge_color, icon) without relying on color alone."""
    if prob >= max(threshold, 0.60):
        return "High risk", "red", ":material/warning:"
    if prob >= threshold:
        return "Moderate risk (flagged)", "orange", ":material/error:"
    return "Low risk (not flagged)", "green", ":material/check_circle:"


def build_curve_df(y_true: np.ndarray, p_new: np.ndarray, p_base: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    grid = np.linspace(0.0, 1.0, 101)
    fpr_n, tpr_n, _ = roc_curve(y_true, p_new)
    fpr_b, tpr_b, _ = roc_curve(y_true, p_base)
    roc_df = pd.DataFrame(
        {
            "fpr": np.round(grid, 3),
            "new_tpr": np.round(np.interp(grid, fpr_n, tpr_n), 4),
            "base_tpr": np.round(np.interp(grid, fpr_b, tpr_b), 4),
            "chance": np.round(grid, 3),
        }
    )

    prec_n, rec_n, _ = precision_recall_curve(y_true, p_new)
    prec_b, rec_b, _ = precision_recall_curve(y_true, p_base)
    pr_df = pd.DataFrame(
        {
            "recall": np.round(grid, 3),
            "new_precision": np.round(np.interp(grid, rec_n[::-1], prec_n[::-1]), 4),
            "base_precision": np.round(np.interp(grid, rec_b[::-1], prec_b[::-1]), 4),
            "baseline_rate": round(float(y_true.mean()), 4),
        }
    )
    return roc_df, pr_df


def score_batch(pipeline, features: list[str], df_in: pd.DataFrame, threshold: float) -> pd.DataFrame:
    out = df_in.copy()
    probs = predict_proba(pipeline, features, out)
    out["AttritionProbability"] = np.round(probs, 4)
    out["Prediction"] = np.where(probs >= threshold, "Flagged (Leave)", "Not flagged (Stay)")
    out["RiskTier"] = [
        "High" if p >= max(threshold, 0.60) else ("Moderate" if p >= threshold else "Low")
        for p in probs
    ]
    return out.sort_values("AttritionProbability", ascending=False).reset_index(drop=True)


bundle = load_model_bundle()
pipeline = bundle["pipeline"]
features = bundle["raw_features"]
data = load_data()
report = load_report()
X_ref = data[features]
y_true = np.array(report["y_true"], dtype=int)
oof_new = np.array(report["oof_new"], dtype=float)
oof_base = np.array(report["oof_baseline"], dtype=float)
best_f1_thr = float(report["best_f1_threshold"])

# --- Header ---
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("HR attrition predictor", icon=":material/analytics:", anchor=False)
    st.badge(
        f"CV ROC AUC {report['cv_new']['roc_auc']:.1%}",
        icon=":material/verified:",
        color="green",
    )
st.caption(
    "Estimate employee turnover risk using a regularized logistic regression pipeline with "
    "engineered tenure, compensation, and satisfaction features."
)

# --- Sidebar controls ---
with st.sidebar:
    st.subheader("Scoring settings", icon=":material/tune:")
    preset_map = {
        "Best F1": best_f1_thr,
        "Balanced": 0.50,
        "High recall": 0.25,
    }
    if "threshold" not in st.session_state:
        st.session_state.threshold = best_f1_thr

    preset = st.segmented_control(
        "Threshold preset",
        list(preset_map.keys()),
        default="Best F1",
        required=False,
        key="threshold_preset",
        help="Quickly pick a decision threshold tuned from 5-fold cross-validation.",
    )
    if preset and st.session_state.get("_last_preset") != preset:
        st.session_state.threshold = preset_map[preset]
        st.session_state._last_preset = preset

    threshold = st.slider(
        "Decision threshold",
        min_value=0.10,
        max_value=0.90,
        step=0.01,
        key="threshold",
        help="Employees at or above this probability are flagged for a supportive check-in.",
    )
    oof_flagged_rate = float((oof_new >= threshold).mean())
    st.caption(
        f"At **{threshold:.0%}**, the model flags **{oof_flagged_rate:.1%}** of employees "
        f"(recall {recall_score(y_true, oof_new >= threshold):.0%}, "
        f"precision {precision_score(y_true, oof_new >= threshold, zero_division=0):.0%})."
    )
    st.info(
        "Use scores to start supportive retention conversations — never for automated "
        "employment decisions. The dataset includes personal attributes such as age, gender, "
        "and marital status.",
        title="Responsible use",
        icon=":material/policy:",
    )
    st.caption(
        f"Model: L2 Logistic Regression (C=0.4) · {report['n_rows']:,} training records · "
        f"base attrition rate {report['attrition_rate']:.1%}."
    )

# --- Main tabs ---
single_tab, batch_tab, insights_tab = st.tabs(
    [
        ":material/person_search: Single employee",
        ":material/upload_file: Batch scoring",
        ":material/analytics: Model insights",
    ]
)

with single_tab:
    left_col, right_col = st.columns([3, 2], gap="medium")

    with left_col:
        with st.card(
            "Employee profile",
            icon=":material/badge:",
            caption="Adjust attributes across tabs, then score attrition risk.",
        ):
            values: dict = {}
            with st.form("employee_form", border=False):
                sub_tabs = st.tabs(list(FIELD_GROUPS.keys()))
                for tab, cols in zip(sub_tabs, FIELD_GROUPS.values()):
                    with tab:
                        grid = st.columns(2)
                        for i, name in enumerate(cols):
                            s = X_ref[name]
                            box = grid[i % 2]
                            label = FEATURE_LABELS.get(name, name)
                            key = f"inp_{name}"
                            if name == "OverTime":
                                values[name] = box.segmented_control(
                                    label, ["No", "Yes"], default="No", required=True, key=key
                                )
                            elif name == "Gender":
                                values[name] = box.segmented_control(
                                    label, ["Female", "Male"], default=s.mode()[0], required=True, key=key
                                )
                            elif name == "MaritalStatus":
                                values[name] = box.segmented_control(
                                    label,
                                    ["Single", "Married", "Divorced"],
                                    default=s.mode()[0],
                                    required=True,
                                    key=key,
                                )
                            elif name == "BusinessTravel":
                                values[name] = box.segmented_control(
                                    label,
                                    list(TRAVEL_LABELS.keys()),
                                    default=s.mode()[0],
                                    required=True,
                                    format_func=lambda v: TRAVEL_LABELS[v],
                                    key=key,
                                )
                            elif name == "StockOptionLevel":
                                values[name] = box.segmented_control(
                                    label,
                                    [0, 1, 2, 3],
                                    default=int(s.mode()[0]),
                                    required=True,
                                    format_func=lambda v: STOCK_LABELS[v],
                                    key=key,
                                )
                            elif name == "PerformanceRating":
                                values[name] = box.segmented_control(
                                    label,
                                    [3, 4],
                                    default=int(s.mode()[0]),
                                    required=True,
                                    format_func=lambda v: PERF_LABELS[v],
                                    key=key,
                                )
                            elif name in ("JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction"):
                                values[name] = box.selectbox(
                                    label,
                                    [1, 2, 3, 4],
                                    index=int(s.mode()[0]) - 1,
                                    format_func=lambda v: SATISFACTION_LABELS[v],
                                    key=key,
                                )
                            elif name == "WorkLifeBalance":
                                values[name] = box.selectbox(
                                    label,
                                    [1, 2, 3, 4],
                                    index=int(s.mode()[0]) - 1,
                                    format_func=lambda v: WLB_LABELS[v],
                                    key=key,
                                )
                            elif name == "JobInvolvement":
                                values[name] = box.selectbox(
                                    label,
                                    [1, 2, 3, 4],
                                    index=int(s.mode()[0]) - 1,
                                    format_func=lambda v: INVOLVEMENT_LABELS[v],
                                    key=key,
                                )
                            elif name == "Education":
                                values[name] = box.selectbox(
                                    label,
                                    [1, 2, 3, 4, 5],
                                    index=int(s.mode()[0]) - 1,
                                    format_func=lambda v: EDUCATION_LABELS[v],
                                    key=key,
                                )
                            elif name == "JobLevel":
                                values[name] = box.segmented_control(
                                    label, [1, 2, 3, 4, 5], default=int(s.mode()[0]), required=True, key=key
                                )
                            elif s.dtype.kind not in "iu":
                                options = sorted(s.unique().tolist())
                                values[name] = box.selectbox(
                                    label, options, index=options.index(s.mode()[0]), key=key
                                )
                            else:
                                step = 100 if name == "MonthlyIncome" else 1
                                values[name] = box.number_input(
                                    label,
                                    min_value=int(s.min()),
                                    max_value=int(s.max()),
                                    value=int(s.median()),
                                    step=step,
                                    key=key,
                                )
                submitted = st.form_submit_button(
                    "Predict attrition risk",
                    type="primary",
                    icon=":material/play_arrow:",
                    width="stretch",
                )

    row_df = pd.DataFrame([values])
    prob = float(predict_proba(pipeline, features, row_df)[0])
    tier_label, tier_color, tier_icon = risk_tier(prob, threshold)
    contrib_df = explain_row(pipeline, row_df, top_n=8)

    with right_col:
        with st.card(
            "Risk assessment",
            icon=":material/speed:",
            caption="Updates when you click Predict attrition risk.",
        ):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(tier_label, icon=tier_icon, color=tier_color)
                st.caption(f"Threshold: {threshold:.0%}")

            gauge_color = "#B91C1C" if prob >= max(threshold, 0.60) else (
                "#C2410C" if prob >= threshold else "#0F766E"
            )
            st.echarts_chart(
                {
                    "series": [
                        {
                            "type": "gauge",
                            "min": 0,
                            "max": 100,
                            "startAngle": 200,
                            "endAngle": -20,
                            "progress": {"show": True, "width": 16, "itemStyle": {"color": gauge_color}},
                            "axisLine": {"lineStyle": {"width": 16}},
                            "axisTick": {"show": False},
                            "splitLine": {"length": 10, "lineStyle": {"width": 2}},
                            "axisLabel": {"distance": 22, "fontSize": 11},
                            "pointer": {"show": True, "length": "58%", "width": 5},
                            "anchor": {"show": True, "size": 10},
                            "detail": {
                                "valueAnimation": True,
                                "fontSize": 32,
                                "fontWeight": 700,
                                "offsetCenter": [0, "55%"],
                                "formatter": "{value}%",
                            },
                            "title": {"offsetCenter": [0, "80%"], "fontSize": 12},
                            "data": [{"value": round(prob * 100, 1), "name": tier_label}],
                            "markLine": {
                                "silent": True,
                                "symbol": "none",
                                "data": [],
                            },
                        }
                    ]
                },
                height=240,
                alt=f"Predicted attrition probability {prob:.1%}, classified as {tier_label}",
            )

            m1, m2 = st.columns(2)
            m1.metric("Leave probability", f"{prob:.1%}")
            m2.metric("vs. threshold", f"{(prob - threshold) * 100:+.1f} pp")

            if prob >= threshold:
                st.warning(
                    "Schedule a supportive stay interview focusing on the top risk drivers below.",
                    title="Recommended action",
                    icon=":material/forum:",
                )
            else:
                st.success(
                    "No immediate attrition flag at the current threshold. Continue routine check-ins.",
                    title="Recommended action",
                    icon=":material/thumb_up:",
                )

    with st.card(
        "Key drivers for this employee",
        icon=":material/waterfall_chart:",
        caption="Exact log-odds contributions from the logistic model (positive raises risk, negative lowers risk).",
    ):
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": 180, "right": 24, "top": 36, "bottom": 28},
                "dataset": {"source": contrib_df},
                "xAxis": {"type": "value", "name": "Log-odds impact", "nameLocation": "middle", "nameGap": 20},
                "yAxis": {"type": "category"},
                "series": [
                    {
                        "type": "bar",
                        "name": "Increases risk",
                        "stack": "impact",
                        "encode": {"x": "increases_risk", "y": "factor"},
                        "itemStyle": {"color": "#B91C1C"},
                    },
                    {
                        "type": "bar",
                        "name": "Reduces risk",
                        "stack": "impact",
                        "encode": {"x": "reduces_risk", "y": "factor"},
                        "itemStyle": {"color": "#0F766E"},
                    },
                ],
            },
            height=max(240, 40 * len(contrib_df) + 60),
            alt="Top positive and negative factors driving this employee's attrition risk",
        )

    if submitted:
        st.toast(f"Scored profile: {prob:.1%} ({tier_label})", icon=":material/check_circle:")

with batch_tab:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        uploaded = st.file_uploader(
            "Upload employee CSV (same columns as HR.csv)",
            type="csv",
            key="batch_uploader",
        )
        use_sample = st.toggle(
            "Use bundled HR.csv sample",
            value=uploaded is None,
            key="use_sample_toggle",
            help="Preview batch scoring immediately with the included 1,470-employee dataset.",
        )
        st.download_button(
            "Download template",
            data=X_ref.head(10).to_csv(index=False),
            file_name="hr_attrition_template.csv",
            mime="text/csv",
            icon=":material/download:",
        )

    scored_df = None
    if uploaded is not None:
        try:
            incoming = pd.read_csv(uploaded, encoding="utf-8-sig")
            scored_df = score_batch(pipeline, features, incoming, threshold)
        except (KeyError, ValueError) as err:
            st.error(
                f"Check that your CSV includes all required columns and valid values. Details: {err}",
                title="Could not score uploaded file",
            )
    elif use_sample:
        scored_df = score_batch(pipeline, features, data.drop(columns=["Attrition"], errors="ignore"), threshold)

    if scored_df is not None:
        n_total = len(scored_df)
        n_flagged = int((scored_df["AttritionProbability"] >= threshold).sum())
        n_high = int((scored_df["RiskTier"] == "High").sum())
        avg_prob = float(scored_df["AttritionProbability"].mean())

        with st.grid(4, gap="medium"):
            st.metric("Employees scored", f"{n_total:,}", border=True, height="stretch")
            st.metric(
                "Flagged at risk",
                f"{n_flagged:,}",
                delta=f"{n_flagged / max(n_total, 1):.1%} of workforce",
                delta_color="off",
                border=True,
                height="stretch",
            )
            st.metric(
                "Average risk",
                f"{avg_prob:.1%}",
                border=True,
                height="stretch",
            )
            st.metric(
                "High risk (≥ 60%)",
                f"{n_high:,}",
                border=True,
                height="stretch",
            )

        c_hist, c_dept = st.columns(2, gap="medium")
        with c_hist.card("Risk score distribution", icon=":material/bar_chart:"):
            bins = np.linspace(0, 1, 11)
            counts, edges = np.histogram(scored_df["AttritionProbability"], bins=bins)
            hist_df = pd.DataFrame(
                {
                    "bucket": [f"{int(edges[i]*100)}–{int(edges[i+1]*100)}%" for i in range(len(counts))],
                    "employees": counts.tolist(),
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "dataset": {"source": hist_df},
                    "xAxis": {"type": "category", "name": "Predicted risk", "nameLocation": "middle", "nameGap": 26},
                    "yAxis": {"type": "value", "name": "Employees"},
                    "series": [{"type": "bar", "name": "Employees", "encode": {"x": "bucket", "y": "employees"}}],
                },
                height=260,
                alt="Distribution of predicted attrition probabilities across scored employees",
            )

        with c_dept.card("Flagged rate by department", icon=":material/apartment:"):
            if "Department" in scored_df.columns:
                dept_df = (
                    scored_df.assign(Flagged=(scored_df["AttritionProbability"] >= threshold).astype(int))
                    .groupby("Department", as_index=False)
                    .agg(Employees=("Flagged", "size"), FlaggedRate=("Flagged", "mean"))
                    .sort_values("FlaggedRate", ascending=False)
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                        "dataset": {"source": dept_df},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "axisLabel": {"formatter": "percent"}},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Flagged rate",
                                "encode": {"x": "Department", "y": "FlaggedRate"},
                                "label": {"show": True, "position": "top", "formatter": "percent"},
                            }
                        ],
                    },
                    height=260,
                    alt="Share of employees flagged at risk in each department",
                )
            else:
                st.caption("Department column not present in uploaded CSV.")

        with st.card("Scored employees", icon=":material/table_chart:"):
            f1, f2 = st.columns([2, 2])
            tier_filter = f1.pills(
                "Filter risk tier",
                ["High", "Moderate", "Low"],
                default=["High", "Moderate", "Low"],
                selection_mode="multi",
                key="batch_tier_filter",
            )
            dept_options = sorted(scored_df["Department"].unique().tolist()) if "Department" in scored_df.columns else []
            dept_filter = f2.multiselect(
                "Filter department",
                dept_options,
                default=dept_options,
                key="batch_dept_filter",
            ) if dept_options else []

            view_df = scored_df.copy()
            if tier_filter:
                view_df = view_df[view_df["RiskTier"].isin(tier_filter)]
            if dept_filter and "Department" in view_df.columns:
                view_df = view_df[view_df["Department"].isin(dept_filter)]

            display_cols = [
                c
                for c in [
                    "EmployeeNumber",
                    "AttritionProbability",
                    "RiskTier",
                    "Prediction",
                    "Department",
                    "JobRole",
                    "OverTime",
                    "MonthlyIncome",
                    "JobSatisfaction",
                    "YearsAtCompany",
                ]
                if c in view_df.columns
            ]
            st.dataframe(
                view_df[display_cols],
                hide_index=True,
                column_config={
                    "AttritionProbability": st.column_config.ProgressColumn(
                        "Attrition risk",
                        min_value=0.0,
                        max_value=1.0,
                        format="percent",
                    ),
                    "MonthlyIncome": st.column_config.NumberColumn("Monthly income", format="$%,d"),
                    "RiskTier": st.column_config.TextColumn("Tier"),
                },
                alt="Scored employees ranked by predicted attrition probability",
            )
            st.download_button(
                "Download scored CSV",
                data=view_df.to_csv(index=False),
                file_name="attrition_predictions.csv",
                mime="text/csv",
                type="primary",
                icon=":material/download:",
            )

with insights_tab:
    st.caption(
        f"Evaluated with leak-free **{report['cv_scheme']}** (no test-set tuning leakage). "
        "Threshold-dependent metrics below update live with the sidebar slider using 5-fold out-of-fold predictions."
    )

    oof_pred_new = (oof_new >= threshold).astype(int)
    oof_pred_base = (oof_base >= threshold).astype(int)

    acc_n, acc_b = accuracy_score(y_true, oof_pred_new), accuracy_score(y_true, oof_pred_base)
    rec_n, rec_b = recall_score(y_true, oof_pred_new), recall_score(y_true, oof_pred_base)
    f1_n, f1_b = f1_score(y_true, oof_pred_new), f1_score(y_true, oof_pred_base)
    prec_n, prec_b = precision_score(y_true, oof_pred_new, zero_division=0), precision_score(
        y_true, oof_pred_base, zero_division=0
    )
    auc_n, auc_b = report["cv_new"]["roc_auc"], report["cv_baseline"]["roc_auc"]
    pr_n, pr_b = report["cv_new"]["pr_auc"], report["cv_baseline"]["pr_auc"]

    with st.grid(4, gap="medium"):
        st.metric(
            "Accuracy (OOF)",
            f"{acc_n:.1%}",
            delta=f"{(acc_n - acc_b) * 100:+.1f} pp vs baseline",
            border=True,
            height="stretch",
        )
        st.metric(
            "ROC AUC (5×5 CV)",
            f"{auc_n:.1%}",
            delta=f"{(auc_n - auc_b) * 100:+.1f} pp vs baseline",
            border=True,
            height="stretch",
        )
        st.metric(
            "PR AUC (5×5 CV)",
            f"{pr_n:.1%}",
            delta=f"{(pr_n - pr_b) * 100:+.1f} pp vs baseline",
            border=True,
            height="stretch",
        )
        st.metric(
            "F1 score (OOF)",
            f"{f1_n:.1%}",
            delta=f"{(f1_n - f1_b) * 100:+.1f} pp vs baseline",
            border=True,
            height="stretch",
        )

    st.caption(
        f"Recall (leavers): **{rec_n:.1%}** (vs {rec_b:.1%} baseline) · "
        f"Precision (leavers): **{prec_n:.1%}** (vs {prec_b:.1%} baseline) · "
        f"Balanced accuracy: **{balanced_accuracy_score(y_true, oof_pred_new):.1%}** · "
        f"Predicting 'stay' for everyone scores **{1 - y_true.mean():.1%}** accuracy."
    )

    roc_df, pr_df = build_curve_df(y_true, oof_new, oof_base)
    c1, c2 = st.columns(2, gap="medium")

    with c1.card("ROC curve (new vs baseline)", icon=":material/show_chart:"):
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": roc_df},
                "xAxis": {"type": "value", "min": 0, "max": 1, "name": "False positive rate", "nameLocation": "middle", "nameGap": 24},
                "yAxis": {"type": "value", "min": 0, "max": 1, "name": "True positive rate"},
                "series": [
                    {"type": "line", "name": f"New model (AUC {roc_auc_score(y_true, oof_new):.3f})", "showSymbol": False, "encode": {"x": "fpr", "y": "new_tpr"}},
                    {"type": "line", "name": f"Baseline GBC (AUC {roc_auc_score(y_true, oof_base):.3f})", "showSymbol": False, "lineStyle": {"type": "dashed"}, "encode": {"x": "fpr", "y": "base_tpr"}},
                    {"type": "line", "name": "Chance", "showSymbol": False, "lineStyle": {"type": "dotted", "width": 1}, "encode": {"x": "fpr", "y": "chance"}},
                ],
            },
            height=290,
            alt="ROC curve comparing the upgraded model against the original gradient boosting baseline",
        )

    with c2.card("Precision–recall curve", icon=":material/query_stats:"):
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": pr_df},
                "xAxis": {"type": "value", "min": 0, "max": 1, "name": "Recall", "nameLocation": "middle", "nameGap": 24},
                "yAxis": {"type": "value", "min": 0, "max": 1, "name": "Precision"},
                "series": [
                    {"type": "line", "name": f"New model (AP {average_precision_score(y_true, oof_new):.3f})", "showSymbol": False, "encode": {"x": "recall", "y": "new_precision"}},
                    {"type": "line", "name": f"Baseline GBC (AP {average_precision_score(y_true, oof_base):.3f})", "showSymbol": False, "lineStyle": {"type": "dashed"}, "encode": {"x": "recall", "y": "base_precision"}},
                    {"type": "line", "name": "No-skill baseline", "showSymbol": False, "lineStyle": {"type": "dotted", "width": 1}, "encode": {"x": "recall", "y": "baseline_rate"}},
                ],
            },
            height=290,
            alt="Precision-recall curve comparing the upgraded model against the baseline",
        )

    c3, c4 = st.columns(2, gap="medium")
    with c3.card("Confusion matrix (OOF)", icon=":material/grid_on:", caption=f"n = {len(y_true):,} at {threshold:.0%} threshold"):
        cm = confusion_matrix(y_true, oof_pred_new)
        cm_df = pd.DataFrame(
            [
                {"predicted": "Stay", "actual": "Stay", "count": int(cm[0, 0])},
                {"predicted": "Leave", "actual": "Stay", "count": int(cm[0, 1])},
                {"predicted": "Stay", "actual": "Leave", "count": int(cm[1, 0])},
                {"predicted": "Leave", "actual": "Leave", "count": int(cm[1, 1])},
            ]
        )
        st.echarts_chart(
            {
                "tooltip": {"position": "top"},
                "grid": {"left": 70, "right": 30, "top": 20, "bottom": 45},
                "dataset": {"source": cm_df},
                "xAxis": {"type": "category", "data": ["Stay", "Leave"], "name": "Predicted", "nameLocation": "middle", "nameGap": 26},
                "yAxis": {"type": "category", "data": ["Leave", "Stay"], "name": "Actual"},
                "visualMap": {"min": 0, "max": int(cm.max()), "show": False},
                "series": [
                    {
                        "type": "heatmap",
                        "encode": {"x": "predicted", "y": "actual", "value": "count"},
                        "label": {"show": True, "fontSize": 18, "fontWeight": 600},
                    }
                ],
            },
            height=290,
            alt=f"Confusion matrix: {cm[0,0]} true stays, {cm[0,1]} false alarms, {cm[1,0]} missed leavers, {cm[1,1]} caught leavers",
        )

    with c4.card("Top global attrition drivers", icon=":material/leaderboard:", caption="Largest standardized logistic coefficients"):
        pre = pipeline.named_steps["pre"]
        clf = pipeline.named_steps["clf"]
        coef_s = pd.Series(
            clf.coef_[0],
            index=[pretty_feature_name(n) for n in pre.get_feature_names_out()],
        )
        top_g = coef_s.reindex(coef_s.abs().nlargest(12).index).sort_values()
        glob_df = pd.DataFrame(
            {
                "factor": top_g.index.tolist(),
                "increases_risk": [round(float(v), 3) if v > 0 else 0.0 for v in top_g.values],
                "reduces_risk": [round(float(v), 3) if v < 0 else 0.0 for v in top_g.values],
            }
        )
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": 185, "right": 20, "top": 32, "bottom": 24},
                "dataset": {"source": glob_df},
                "xAxis": {"type": "value"},
                "yAxis": {"type": "category"},
                "series": [
                    {"type": "bar", "name": "Increases risk", "stack": "g", "encode": {"x": "increases_risk", "y": "factor"}, "itemStyle": {"color": "#B91C1C"}},
                    {"type": "bar", "name": "Reduces risk", "stack": "g", "encode": {"x": "reduces_risk", "y": "factor"}, "itemStyle": {"color": "#0F766E"}},
                ],
            },
            height=330,
            alt="Top 12 global model coefficients increasing or reducing employee attrition risk",
        )

    with st.expander("Benchmark comparison & modeling notes", icon=":material/science:"):
        comp_df = pd.DataFrame(
            [
                {
                    "Evaluation": "5×5 Repeated Stratified CV (seed 99)",
                    "Model": "Baseline GBC (raw)",
                    **report["cv_baseline"],
                },
                {
                    "Evaluation": "5×5 Repeated Stratified CV (seed 99)",
                    "Model": "Upgraded LogReg + FE",
                    **report["cv_new"],
                },
                {
                    "Evaluation": f"Original split (n={report['orig_split']['n_test']})",
                    "Model": "Baseline GBC (raw)",
                    **report["orig_split"]["baseline"],
                },
                {
                    "Evaluation": f"Original split (n={report['orig_split']['n_test']})",
                    "Model": "Upgraded LogReg + FE",
                    **report["orig_split"]["new"],
                },
            ]
        )
        st.dataframe(
            comp_df,
            hide_index=True,
            column_config={
                "accuracy": st.column_config.NumberColumn("Accuracy", format="%.4f"),
                "roc_auc": st.column_config.NumberColumn("ROC AUC", format="%.4f"),
                "pr_auc": st.column_config.NumberColumn("PR AUC", format="%.4f"),
                "f1": st.column_config.NumberColumn("F1 (at 0.50)", format="%.4f"),
                "brier": st.column_config.NumberColumn("Brier ↓", format="%.4f"),
            },
            alt="Comparison table of baseline gradient boosting versus upgraded logistic regression across cross-validation and original holdout split",
        )
        st.markdown(
            "**What improved accuracy:**\n"
            "- Dropped synthetic noise rate columns (`DailyRate`, `HourlyRate`, `MonthlyRate`).\n"
            "- Added domain features: mean satisfaction, low-satisfaction count, overtime × dissatisfaction and distance interactions, income ratios (`IncomePerYearExp`, `IncomePerAge`, `IncomePerJobLevel`, `LogMonthlyIncome`), tenure/promotion ratios, and estimated career start age.\n"
            "- One-hot encoded `StockOptionLevel`, `JobLevel`, and `JobSatisfaction` so the model captures non-linear jumps (for example, zero vs. non-zero stock options).\n"
            "- Replaced the default `GradientBoostingClassifier` with L2-regularized `LogisticRegression(C=0.4)`."
        )

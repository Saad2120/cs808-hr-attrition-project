"""HR Attrition: interactive dashboard (4 views).

Run from the repository root:  python -m streamlit run app.py
Reads only the files written by src/prepare.py and src/train.py; never retrains.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config  # noqa: E402
from src.features import add_engineered_features  # noqa: E402

PURPLE, ORANGE, GREY = "#534AB7", "#D85A30", "#9AA0A6"
st.set_page_config(page_title="HR Attrition Dashboard", layout="wide")


# ------------------------------------------------------------------ data loading
@st.cache_data
def load_tables():
    feats = pd.read_parquet(config.FEATURES)
    report = json.loads(config.PREP_REPORT.read_text())
    preds = pd.read_parquet(config.OUTPUTS / "predictions.parquet")
    raw = pd.read_csv(config.RAW_CSV)
    return feats, report, preds, raw


@st.cache_resource
def load_bundle():
    return joblib.load(config.MODEL_BUNDLE)


missing = [p for p in (config.FEATURES, config.PREP_REPORT, config.MODEL_BUNDLE)
           if not p.exists()]
if missing:
    st.error("Pipeline outputs not found. From the repository root run:\n\n"
             "`python src/prepare.py` then `python src/train.py`")
    st.stop()

feats, report, preds, raw = load_tables()
bundle = load_bundle()
SYSTEM_CARD_CAVEATS = (
    "**Decision support only.** Scores come from a fictional IBM sample (1,470 employees), "
    "so they show associations, not causes. Never use a score alone for hiring, firing, "
    "pay or promotion decisions. Use it to prioritise supportive retention conversations, "
    "and review the subgroup error audit first. See SYSTEM_CARD.md."
)


def rate_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = df.groupby(by, observed=True)[config.TARGET_FLAG].agg(leavers="sum", employees="count")
    g["rate"] = g["leavers"] / g["employees"]
    g["label"] = g.apply(lambda r: f"{r.rate:.1%} ({int(r.leavers)} of {int(r.employees)})",
                         axis=1)
    return g.reset_index()


def strip_order_prefix(s: pd.Series) -> pd.Series:
    """'1 Low (<3K)' -> 'Low (<3K)'; the numeric prefix only exists for sorting."""
    return s.astype(str).str.replace(r"^\d ", "", regex=True)


st.title("HR Attrition: pipeline and decision dashboard")
st.caption(f"Model: {bundle['model_name']} {bundle['params']} · trained "
           f"{bundle['trained_at']} · data sha256 {bundle['raw_sha256'][:12]}…")

tab1, tab2, tab3, tab4 = st.tabs(["1 · Data health", "2 · Explore", "3 · Model lab",
                                  "4 · Live scoring"])

# ================================================================== 1. Data health
with tab1:
    st.subheader("Source, grain and provenance")
    c1, c2 = st.columns([2, 1])
    c1.markdown(
        f"- **Source file:** `{report['source_file']}` (IBM HR Analytics sample; fictional "
        f"data created by IBM data scientists)\n"
        f"- **Grain:** {report['grain']}\n"
        f"- **Primary key:** `{config.PRIMARY_KEY}`\n"
        f"- **Raw file SHA-256:** `{report['raw_sha256']}`\n"
        f"- **Time dimension:** none (single snapshot), so missingness is shown by column "
        f"and by department rather than by period.")
    n_pass = sum(c["passed"] for c in report["contract_checks"])
    n_all = len(report["contract_checks"])
    if report["contract_passed"]:
        c2.success(f"Data Contract: {n_pass}/{n_all} checks passed")
    else:
        c2.error(f"Data Contract: {n_all - n_pass} of {n_all} checks FAILED")

    st.subheader("Row reconciliation")
    rc = report["row_counts"]
    m = st.columns(4)
    m[0].metric("Raw rows", f"{rc['raw_rows']:,}")
    m[1].metric("After validation", f"{rc['validated_rows']:,}")
    m[2].metric("Feature table rows", f"{rc['feature_rows']:,}")
    m[3].metric("Rows dropped", f"{rc['rows_dropped']:,}")

    st.subheader("Missing values")
    left, right = st.columns(2)
    raw_missing = int(raw.isna().sum().sum())
    left.markdown(f"**Raw file:** {raw_missing} missing cells across "
                  f"{raw.shape[0]:,} rows × {raw.shape[1]} columns.")
    miss = pd.DataFrame({"column": list(report["missing_after_prep"]),
                         "missing": list(report["missing_after_prep"].values())})
    if len(miss):
        miss["share"] = miss["missing"] / rc["feature_rows"]
        fig = px.bar(miss, x="share", y="column", orientation="h",
                     text=miss.apply(lambda r: f"{r.missing} of {rc['feature_rows']:,}", axis=1),
                     color_discrete_sequence=[PURPLE])
        fig.update_layout(xaxis_tickformat=".0%", xaxis_range=[0, max(0.2, miss.share.max() * 1.2)],
                          height=230, margin=dict(l=0, r=0, t=30, b=0),
                          title="Engineered ratios left as NaN on purpose (undefined: ÷0)",
                          xaxis_title="Share of rows missing", yaxis_title=None)
        left.plotly_chart(fig, width="stretch")
        left.caption("They are imputed later, with the training-set median, inside the "
                     "model pipeline. They are never zero-filled.")
        by_dept = (feats.groupby("Department")[list(report["missing_after_prep"])]
                   .apply(lambda d: d.isna().mean()).round(3))
        right.markdown("**Missing share by department**")
        right.dataframe(by_dept.style.format("{:.1%}"), width="stretch")

    st.subheader("Data Contract checks")
    checks = pd.DataFrame(report["contract_checks"])
    checks.insert(0, "status", np.where(checks["passed"], "✅ pass", "❌ fail"))
    only_failed = st.toggle("Show failed checks only", value=False)
    st.dataframe(checks[~checks["passed"]] if only_failed else checks,
                 width="stretch", hide_index=True, height=320)

# ================================================================== 2. Explore
with tab2:
    st.subheader("Filter the workforce")
    f = st.columns(5)
    flt = {
        "Department": f[0].multiselect("Department", sorted(feats["Department"].unique())),
        "JobRole": f[1].multiselect("Job role", sorted(feats["JobRole"].unique())),
        "Gender": f[2].multiselect("Gender", sorted(feats["Gender"].unique())),
        "AgeGroup": f[3].multiselect("Age group", sorted(feats["AgeGroup"].unique())),
        "OverTime": f[4].multiselect("Overtime", ["Yes", "No"]),
    }
    view = feats
    for col, vals in flt.items():
        if vals:
            view = view[view[col].isin(vals)]

    if view.empty:
        st.warning("No employees match these filters.")
    else:
        n, leavers = len(view), int(view[config.TARGET_FLAG].sum())
        company = feats[config.TARGET_FLAG].mean()
        k = st.columns(4)
        k[0].metric("Employees in view", f"{n:,}", help=f"of {len(feats):,} in total")
        k[1].metric("Leavers", f"{leavers:,}")
        k[2].metric("Attrition rate", f"{leavers / n:.1%}",
                    delta=f"{(leavers / n - company) * 100:+.1f} pts vs company {company:.1%}",
                    delta_color="inverse")
        k[3].metric("Median monthly income", f"${view['MonthlyIncome'].median():,.0f}")
        st.caption(f"Attrition rate = leavers ÷ employees in view ({leavers} ÷ {n}).")

        dims = {"Overtime": "OverTime", "Job role": "JobRole", "Department": "Department",
                "Age group": "AgeGroup", "Income band": "IncomeBand",
                "Tenure band": "TenureBand", "Marital status": "MaritalStatus",
                "Stock option level": "StockOptionLevel", "Business travel": "BusinessTravel",
                "Job level": "JobLevel", "Work-life balance (1 = bad)": "WorkLifeBalance",
                "Job satisfaction (1 = low)": "JobSatisfaction"}
        left, right = st.columns(2)
        dim_label = left.selectbox("Break attrition down by", list(dims), index=0)
        t = rate_table(view, dims[dim_label])
        col = dims[dim_label]
        t["group"] = strip_order_prefix(t[col])
        if col in ("IncomeBand", "TenureBand", "AgeGroup", "JobLevel", "StockOptionLevel",
                   "WorkLifeBalance", "JobSatisfaction"):
            t = t.sort_values(col)
        else:
            t = t.sort_values("rate")
        t["vs_company"] = np.where(t["rate"] > company, "Above company average",
                                   "At or below average")
        fig = px.bar(t, x="rate", y="group", orientation="h", text="label", color="vs_company",
                     color_discrete_map={"Above company average": ORANGE,
                                         "At or below average": PURPLE})
        fig.add_vline(x=company, line_dash="dash", line_color=GREY,
                      annotation_text=f"Company {company:.1%}", annotation_position="top")
        fig.update_layout(xaxis_tickformat=".0%", xaxis_range=[0, max(0.5, t.rate.max() * 1.25)],
                          yaxis_title=None, xaxis_title="Attrition rate", legend_title=None,
                          legend_orientation="h", legend_y=-0.2, height=430,
                          margin=dict(l=0, r=10, t=30, b=0),
                          yaxis_type="category")
        left.plotly_chart(fig, width="stretch")

        # Overtime x marital status heatmap: the two strongest categorical signals.
        hm = (view.groupby(["MaritalStatus", "OverTime"])[config.TARGET_FLAG]
              .agg(["mean", "count"]).reset_index())
        z = hm.pivot(index="MaritalStatus", columns="OverTime", values="mean")
        cnt = hm.pivot(index="MaritalStatus", columns="OverTime", values="count")
        text = z.map(lambda v: "" if pd.isna(v) else f"{v:.0%}") + \
            cnt.map(lambda v: "" if pd.isna(v) else f"<br>n={int(v)}")
        fig2 = go.Figure(go.Heatmap(z=z.values, x=[f"Overtime: {c}" for c in z.columns],
                                    y=z.index, text=text.values, texttemplate="%{text}",
                                    colorscale=[[0, "#EEEDFE"], [1, ORANGE]], zmin=0, zmax=0.6,
                                    colorbar=dict(tickformat=".0%", title="Rate")))
        fig2.update_layout(title="Attrition rate: overtime × marital status", height=430,
                           margin=dict(l=0, r=0, t=50, b=0))
        right.plotly_chart(fig2, width="stretch")

        left2, right2 = st.columns(2)
        tb = rate_table(view, "TenureBand")
        tb["band"] = strip_order_prefix(tb["TenureBand"])
        fig3 = px.line(tb, x="band", y="rate", markers=True, text="label",
                       color_discrete_sequence=[PURPLE])
        fig3.update_traces(textposition="top center")
        fig3.update_layout(title="Attrition falls with tenure", yaxis_tickformat=".0%",
                           yaxis_range=[0, max(0.4, tb.rate.max() * 1.3)], xaxis_title="Years at company",
                           yaxis_title="Attrition rate", height=380,
                           margin=dict(l=0, r=0, t=50, b=0))
        left2.plotly_chart(fig3, width="stretch")

        box = view.assign(Status=np.where(view[config.TARGET_FLAG] == 1, "Left", "Stayed"))
        fig4 = px.box(box, x="Status", y="MonthlyIncome", color="Status",
                      color_discrete_map={"Left": ORANGE, "Stayed": PURPLE},
                      category_orders={"Status": ["Stayed", "Left"]})
        fig4.update_layout(title="Monthly income: leavers vs stayers", showlegend=False,
                           yaxis_tickprefix="$", yaxis_rangemode="tozero", height=380,
                           margin=dict(l=0, r=0, t=50, b=0))
        right2.plotly_chart(fig4, width="stretch")

# ================================================================== 3. Model lab
with tab3:
    st.subheader("Baseline vs models (same features, preprocessing and splits)")
    rows = []
    for fam, m in bundle["metrics"].items():
        for split in ("val", "test"):
            r = m[split]
            rows.append({"Model": fam + (" ★ selected" if fam == bundle["model_name"] else ""),
                         "Params": json.dumps(m["params"]), "Split": split, "PR-AUC": r["pr_auc"],
                         "ROC-AUC": r["roc_auc"], "Threshold": r["threshold"],
                         "Precision": r["precision"], "Recall": r["recall"], "F1": r["f1"],
                         "Expected cost": r["expected_cost"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Model, hyperparameters and threshold were all chosen on validation. Test was "
               "scored once with the frozen model. PR-AUC of the majority baseline = share of "
               f"leavers. Expected cost = {bundle['cost_fn']:g} × missed leavers + "
               f"{bundle['cost_fp']:g} × false alarms.")

    st.subheader("Threshold lab")
    c = st.columns([1, 1, 2])
    split = c[0].radio("Evaluate on", ["val", "test"],
                       format_func={"val": "Validation (for tuning)",
                                    "test": "Test (report only)"}.get)
    model_opts = [m for m in bundle["metrics"] if m != "Majority baseline"]
    model_choice = c[1].selectbox("Model", model_opts,
                                  index=model_opts.index(bundle["model_name"]))
    thr = c[2].slider("Decision threshold (flag employee if risk ≥ threshold)", 0.05, 0.95,
                      float(bundle["threshold"]), 0.01)
    if split == "test":
        st.info("Tuning the threshold on test would leak test information into the model. "
                "This view is for reporting only; the saved threshold was set on validation.")

    p = preds[(preds["split"] == split) & (preds["model"] == model_choice)]
    y, s = p["y_true"].to_numpy(), p["proba"].to_numpy()
    pred = (s >= thr).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    k = st.columns(5)
    k[0].metric("Precision", f"{tp / max(tp + fp, 1):.1%}", help=f"{tp} of {tp + fp} flagged left")
    k[1].metric("Recall", f"{tp / max(tp + fn, 1):.1%}", help=f"{tp} of {tp + fn} leavers caught")
    k[2].metric("Flagged employees", f"{tp + fp} of {len(y)}")
    k[3].metric("Missed leavers (FN)", fn)
    k[4].metric("Expected cost", f"{bundle['cost_fn'] * fn + bundle['cost_fp'] * fp:,.0f}")

    left, right = st.columns(2)
    cm = np.array([[tn, fp], [fn, tp]])
    fig = go.Figure(go.Heatmap(z=cm, x=["Predicted stay", "Predicted leave"],
                               y=["Actually stayed", "Actually left"], text=cm,
                               texttemplate="%{text}", colorscale=[[0, "#EEEDFE"], [1, PURPLE]],
                               showscale=False))
    fig.update_layout(title=f"Confusion matrix ({split}, n = {len(y)})", height=360,
                      yaxis_autorange="reversed", margin=dict(l=0, r=0, t=50, b=0))
    left.plotly_chart(fig, width="stretch")

    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    curve = []
    for t_ in grid:
        pr = (s >= t_).astype(int)
        tp_, fp_ = ((pr == 1) & (y == 1)).sum(), ((pr == 1) & (y == 0)).sum()
        fn_ = ((pr == 0) & (y == 1)).sum()
        curve.append({"threshold": t_, "Precision": tp_ / max(tp_ + fp_, 1),
                      "Recall": tp_ / max(tp_ + fn_, 1),
                      "Cost": bundle["cost_fn"] * fn_ + bundle["cost_fp"] * fp_})
    curve = pd.DataFrame(curve)
    fig = go.Figure()
    fig.add_scatter(x=curve.threshold, y=curve.Precision, name="Precision", line_color=PURPLE)
    fig.add_scatter(x=curve.threshold, y=curve.Recall, name="Recall", line_color=ORANGE)
    fig.add_scatter(x=curve.threshold, y=curve.Cost, name="Expected cost", yaxis="y2",
                    line=dict(color=GREY, dash="dot"))
    fig.add_vline(x=thr, line_color="black", line_dash="dash")
    fig.update_layout(title="Precision, recall and cost by threshold", height=360,
                      yaxis=dict(tickformat=".0%", range=[0, 1.02], title="Rate"),
                      yaxis2=dict(overlaying="y", side="right", title="Cost", rangemode="tozero"),
                      xaxis_title="Threshold", legend_orientation="h", legend_y=-0.25,
                      margin=dict(l=0, r=0, t=50, b=0))
    right.plotly_chart(fig, width="stretch")

    st.subheader("Subgroup error audit")
    by = st.selectbox("Audit by", ["Gender", "Department", "AgeGroup", "MaritalStatus",
                                   "OverTime", "JobLevel"])
    audit = p.merge(feats[[config.PRIMARY_KEY, by]], on=config.PRIMARY_KEY)
    audit["pred"] = (audit["proba"] >= thr).astype(int)

    def _audit(g: pd.DataFrame) -> pd.Series:
        tp_ = ((g.pred == 1) & (g.y_true == 1)).sum()
        fp_ = ((g.pred == 1) & (g.y_true == 0)).sum()
        fn_ = ((g.pred == 0) & (g.y_true == 1)).sum()
        neg = (g.y_true == 0).sum()
        return pd.Series({"Employees": len(g), "Leavers": int(g.y_true.sum()),
                          "Flagged": int(g.pred.sum()),
                          "Recall": tp_ / (tp_ + fn_) if tp_ + fn_ else np.nan,
                          "Precision": tp_ / (tp_ + fp_) if tp_ + fp_ else np.nan,
                          "False-positive rate": fp_ / neg if neg else np.nan})
    tbl = audit.groupby(by).apply(_audit, include_groups=False).reset_index()
    tbl["Note"] = np.where(tbl["Leavers"] < 10, "⚠ fewer than 10 leavers: unreliable", "")
    st.dataframe(tbl.style.format({"Recall": "{:.0%}", "Precision": "{:.0%}",
                                   "False-positive rate": "{:.0%}"}, na_rep="n/a"),
                 hide_index=True, width="stretch")
    st.caption("Large gaps in recall or false-positive rate between groups mean the model "
               "would miss leavers, or over-flag people, unevenly. Read together with the "
               "System Card.")

    pipe = bundle["pipeline"]
    if hasattr(pipe.named_steps["model"], "coef_"):
        names = pipe.named_steps["prep"].get_feature_names_out()
        coefs = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names],
                              "coef": pipe.named_steps["model"].coef_[0]})
        coefs = coefs.reindex(coefs.coef.abs().sort_values(ascending=False).index).head(15)
        coefs["direction"] = np.where(coefs.coef > 0, "Raises risk", "Lowers risk")
        fig = px.bar(coefs.iloc[::-1], x="coef", y="feature", orientation="h", color="direction",
                     color_discrete_map={"Raises risk": ORANGE, "Lowers risk": PURPLE})
        fig.update_layout(title="Top 15 model coefficients (standardised inputs; association, "
                                "not causation)", height=480, yaxis_title=None,
                          xaxis_title="Log-odds coefficient", legend_title=None,
                          margin=dict(l=0, r=0, t=50, b=0))
        st.plotly_chart(fig, width="stretch")

# ================================================================== 4. Live scoring
RAW_INPUTS_NUM = [c for c in config.NUMERIC_FEATURES
                  if c not in ("TenureShareOfCareer", "YearsPerCompany", "IncomePerJobLevel",
                               "PromotionGapShare")]


def validate_and_score(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return scored rows plus human-readable warnings. Never retrains."""
    warnings: list[str] = []
    df = df.copy()
    for c in RAW_INPUTS_NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = add_engineered_features(df)
    for c in RAW_INPUTS_NUM:
        lo, hi = bundle["numeric_ranges"][c]
        n_missing = int(df[c].isna().sum())
        if n_missing:
            warnings.append(f"{c}: {n_missing} missing value(s). They will be filled with the "
                            "training median, so the prediction is less reliable.")
        out = df[c].notna() & ((df[c] < lo) | (df[c] > hi))
        if out.any():
            warnings.append(f"{c}: {int(out.sum())} value(s) outside the training range "
                            f"[{lo:g}, {hi:g}]. The model is extrapolating.")
    for c in config.CATEGORICAL_FEATURES:
        seen = set(bundle["categories"][c])
        unseen = df[c].notna() & ~df[c].isin(seen)
        if unseen.any():
            warnings.append(f"{c}: unseen value(s) {sorted(df.loc[unseen, c].unique())}. "
                            "This feature is ignored for those rows.")
        if df[c].isna().any():
            warnings.append(f"{c}: missing value(s), filled with the most common category.")
    X = df[bundle["numeric_features"] + bundle["categorical_features"]]
    df["attrition_risk"] = bundle["pipeline"].predict_proba(X)[:, 1]
    df["decision"] = np.where(df["attrition_risk"] >= bundle["threshold"],
                              "Flag: offer retention conversation", "No action")
    return df, warnings


with tab4:
    st.subheader("Score an employee with the saved model")
    st.warning(SYSTEM_CARD_CAVEATS)
    mode = st.radio("Input", ["Form", "CSV upload"], horizontal=True)

    if mode == "Form":
        defaults = feats.drop(columns=[config.TARGET, config.TARGET_FLAG]).median(numeric_only=True)
        with st.form("score_form"):
            cols = st.columns(4)
            vals: dict = {}
            for i, c in enumerate(config.CATEGORICAL_FEATURES):
                opts = bundle["categories"][c]
                default = feats[c].mode()[0]
                vals[c] = cols[i % 4].selectbox(c, opts, index=opts.index(default))
            for i, c in enumerate(RAW_INPUTS_NUM):
                vals[c] = cols[i % 4].number_input(
                    c, value=float(defaults[c]), step=1.0, format="%.0f",
                    help=f"Training range {bundle['numeric_ranges'][c][0]:g} – "
                         f"{bundle['numeric_ranges'][c][1]:g}. Clear the box to test a "
                         "missing value.")
            submitted = st.form_submit_button("Score", type="primary")
        if submitted:
            scored, warns = validate_and_score(pd.DataFrame([vals]))
            for w in warns:
                st.warning(w)
            r = scored.iloc[0]
            a, b = st.columns(2)
            a.metric("Predicted attrition risk", f"{r.attrition_risk:.1%}",
                     help=f"Decision threshold {bundle['threshold']:.0%} (set on validation)")
            (b.error if r.attrition_risk >= bundle["threshold"] else b.success)(r.decision)
            st.caption(f"Company base rate: {feats[config.TARGET_FLAG].mean():.1%}. The risk is "
                       "a model score from historic patterns, not a certainty.")
    else:
        need = config.CATEGORICAL_FEATURES + RAW_INPUTS_NUM
        st.caption("The CSV needs these columns (extra columns are kept): " + ", ".join(need))
        template = raw[need].head(5)
        st.download_button("Download a 5-row template", template.to_csv(index=False),
                           "scoring_template.csv", "text/csv")
        up = st.file_uploader("Upload CSV", type="csv")
        if up is not None:
            try:
                df_up = pd.read_csv(up)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not read the CSV: {exc}")
                st.stop()
            absent = [c for c in need if c not in df_up.columns]
            if absent:
                st.error(f"Missing required columns: {absent}")
            elif df_up.empty:
                st.error("The file has no rows.")
            else:
                scored, warns = validate_and_score(df_up)
                for w in warns:
                    st.warning(w)
                flagged = int((scored["attrition_risk"] >= bundle["threshold"]).sum())
                st.success(f"Scored {len(scored)} rows: {flagged} flagged at threshold "
                           f"{bundle['threshold']:.0%}.")
                show = scored[["attrition_risk", "decision"] + need]
                st.dataframe(show.style.format({"attrition_risk": "{:.1%}"}),
                             hide_index=True, width="stretch")
                st.download_button("Download scores", show.to_csv(index=False),
                                   "attrition_scores.csv", "text/csv")

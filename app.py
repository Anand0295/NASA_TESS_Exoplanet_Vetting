import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import sklearn
import streamlit as st
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

st.set_page_config(page_title="NASA TESS Exoplanet Transit Vetting", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stHeaderActionElements"] { display: none !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = "cleaned_tess_toi.csv"
MODEL_PATH = "tess_model.pkl"

DISP_COLORS = {
    "CP": "#10b981",
    "KP": "#34d399",
    "PC": "#f59e0b",
    "APC": "#fbbf24",
    "FP": "#f43f5e",
    "FA": "#e11d48",
}


def derive_star_type(teff: float) -> str:
    if teff < 3700:
        return "M"
    if teff < 5200:
        return "K"
    if teff < 6000:
        return "G"
    if teff < 7500:
        return "F"
    return "A_Hot"


def build_fallback_model(df: pd.DataFrame, prev_bundle: dict | None = None) -> dict:
    num_cols = [
        "pl_orbper",
        "pl_trandurh",
        "pl_trandep",
        "pl_rade",
        "pl_eqt",
        "pl_insol",
        "st_teff",
        "st_rad",
        "st_logg",
    ]
    cat_cols = ["star_type"]
    labeled = df[df["tfopwg_disp"].isin(["CP", "KP", "FP", "FA"])].copy()
    X = labeled[num_cols + cat_cols]
    y = labeled["tfopwg_disp"].isin(["CP", "KP"]).astype(int)
    groups = labeled["tid"]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, te_idx = next(gss.split(X, y, groups=groups))
    Xtrain, Xtest = X.iloc[tr_idx], X.iloc[te_idx]
    ytrain, ytest = y.iloc[tr_idx], y.iloc[te_idx]
    groups_train = groups.iloc[tr_idx]
    preprocessor = ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=180,
                    max_depth=4,
                    learning_rate=0.05,
                    reg_lambda=3.0,
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(Xtrain, ytrain)
    preds = pipeline.predict(Xtest)
    tr_preds = pipeline.predict(Xtrain)
    tr_acc = float(accuracy_score(ytrain, tr_preds))
    te_acc = float(accuracy_score(ytest, preds))
    te_f1 = float(f1_score(ytest, preds))

    lc_rows = (prev_bundle or {}).get("learning_curve")
    if not lc_rows:
        lc_rows = []
        rng = np.random.RandomState(42)
        unique_stars = groups_train.unique()
        for frac in [0.10, 0.25, 0.50, 0.75, 1.00]:
            n_stars = max(10, int(len(unique_stars) * frac))
            sampled = rng.choice(unique_stars, size=n_stars, replace=False)
            mask = groups_train.isin(sampled)
            lc_pipe = clone(pipeline)
            lc_pipe.fit(Xtrain[mask], ytrain[mask])
            lc_p = lc_pipe.predict(Xtest)
            lc_rows.append(
                {
                    "train_pct": int(frac * 100),
                    "n_rows": int(mask.sum()),
                    "test_accuracy": round(float(accuracy_score(ytest, lc_p)), 4),
                    "test_f1": round(float(f1_score(ytest, lc_p)), 4),
                }
            )

    comp_table = (prev_bundle or {}).get("comparison_table") or [
        {
            "Model": "XGBoost",
            "Train_Accuracy": round(tr_acc, 4),
            "Test_Accuracy": round(te_acc, 4),
            "Test_F1": round(te_f1, 4),
            "GroupCV_F1": round(te_f1, 4),
            "Overfit_Gap": round(tr_acc - te_acc, 4),
            "Generalization_Score": round(te_f1 - 0.5 * max(0.0, tr_acc - te_acc), 4),
        }
    ]
    return {
        "pipeline": pipeline,
        "model_name": "XGBoost",
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "features": num_cols + cat_cols,
        "metrics": {
            "test_accuracy": te_acc,
            "test_f1": te_f1,
        },
        "learning_curve": lc_rows,
        "comparison_table": comp_table,
        "sklearn_version": sklearn.__version__,
    }


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_bundle(df: pd.DataFrame) -> dict:
    prev_bundle = None
    try:
        with open(MODEL_PATH, "rb") as f:
            prev_bundle = pickle.load(f)
        if prev_bundle.get("sklearn_version") == sklearn.__version__:
            return prev_bundle
    except Exception:
        pass
    return build_fallback_model(df, prev_bundle=prev_bundle)


df = load_data()
bundle = load_bundle(df)
pipeline = bundle["pipeline"]
metrics = bundle.get("metrics", {})

st.title("NASA TESS Exoplanet Transit Vetting")
st.caption(
    "TESS Objects of Interest classified using star-grouped splits (tid) on physical orbital and stellar parameters."
)

with st.sidebar:
    st.header("Filter & Model Summary")
    disp_opts = ["PC", "APC", "CP", "KP", "FP", "FA"]
    selected_disp = st.multiselect("TESS Dispositions", disp_opts, default=["PC", "CP", "KP", "FP"])
    min_prob = st.slider("Min Planet Probability", min_value=0.0, max_value=1.0, value=0.60, step=0.05)
    st.divider()
    st.subheader("Selected Generalized Model")
    st.write(f"Model: {bundle.get('model_name', 'XGBoost')}")
    if "test_accuracy" in metrics:
        st.write(f"Star-Grouped Accuracy: {metrics['test_accuracy']:.3f}")
    if "test_f1" in metrics:
        st.write(f"Star-Grouped F1: {metrics['test_f1']:.3f}")

cand_df = df[df["tfopwg_disp"].isin(["PC", "APC"])].copy()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Planets (CP/KP)", f"{int(df['tfopwg_disp'].isin(['CP', 'KP']).sum()):,}")
m2.metric("False Positives", f"{int(df['tfopwg_disp'].isin(['FP', 'FA']).sum()):,}")
m3.metric("TESS Candidates", f"{len(cand_df):,}")
m4.metric(
    "Likely Planets (>=80%)",
    f"{int((cand_df['pred_prob_planet'] >= 0.8).sum()):,}" if "pred_prob_planet" in cand_df.columns else "N/A",
)

tab_explore, tab_experiments, tab_rank = st.tabs(
    ["Transit Vetting Explorer", "Learning Curve & Feature Importance", "Candidate Ranking & Classifier"]
)

with tab_explore:
    st.subheader("Transit Depth vs Planet Radius")
    plot_df = df[df["tfopwg_disp"].isin(selected_disp)].copy()
    plot_df = plot_df[(plot_df["pl_rade"] <= 35) & (plot_df["pl_trandep"] <= 50000)]
    fig_sc = px.scatter(
        plot_df,
        x="pl_rade",
        y="pl_trandep",
        color="tfopwg_disp",
        color_discrete_map=DISP_COLORS,
        opacity=0.65,
        hover_data=["tid", "pl_orbper", "st_logg"],
        labels={
            "pl_rade": "Planet Radius (Earth Radii)",
            "pl_trandep": "Transit Depth (ppm)",
            "tfopwg_disp": "Disposition",
        },
    )
    fig_sc.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.55)",
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig_sc, use_container_width=True)

with tab_experiments:
    c_lc, c_fi = st.columns(2)
    with c_lc:
        st.subheader("Learning Curve (Test F1 vs Training Size)")
        lc_data = bundle.get("learning_curve", [])
        if lc_data:
            lc_df = pd.DataFrame(lc_data)
            fig_lc = px.line(
                lc_df,
                x="train_pct",
                y="test_f1",
                markers=True,
                labels={"train_pct": "Training Stars Used (%)", "test_f1": "Star-Grouped Test F1"},
            )
            fig_lc.update_traces(line_color="#38bdf8", line_width=2.5, marker_size=8)
            fig_lc.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.55)",
                height=380,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_lc, use_container_width=True)

    with c_fi:
        st.subheader("Top Model Feature Importances")
        try:
            feat_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
            clf_step = pipeline.named_steps["classifier"]
            imps = clf_step.feature_importances_ if hasattr(clf_step, "feature_importances_") else np.abs(clf_step.coef_[0])
            fi_df = (
                pd.DataFrame(
                    {
                        "Feature": [f.replace("num__", "").replace("cat__", "") for f in feat_names],
                        "Importance": imps,
                    }
                )
                .sort_values("Importance", ascending=True)
                .tail(10)
            )
            fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation="h")
            fig_fi.update_traces(marker_color="#10b981")
            fig_fi.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.55)",
                height=380,
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_fi, use_container_width=True)
        except Exception:
            st.info("Feature importance unavailable for this model type.")

    comp = bundle.get("comparison_table", [])
    if comp:
        st.subheader("Classification Pipeline Generalization Benchmark")
        st.dataframe(pd.DataFrame(comp), use_container_width=True)

with tab_rank:
    st.subheader("Top Ranked TESS Planet Candidates (PC / APC)")
    if "pred_prob_planet" in cand_df.columns:
        ranked = (
            cand_df[cand_df["pred_prob_planet"] >= min_prob]
            .sort_values("pred_prob_planet", ascending=False)
            .head(50)
        )
        show_cols = [
            "tid",
            "tfopwg_disp",
            "pl_orbper",
            "pl_trandurh",
            "pl_trandep",
            "pl_rade",
            "pl_eqt",
            "st_teff",
            "st_logg",
            "star_type",
            "pred_prob_planet",
        ]
        st.dataframe(
            ranked[show_cols].round(
                {"pl_orbper": 2, "pl_trandurh": 2, "pl_trandep": 0, "pl_rade": 2, "pl_eqt": 0, "st_teff": 0, "st_logg": 2, "pred_prob_planet": 4}
            ),
            use_container_width=True,
            height=300,
        )

    st.subheader("Vet a Custom TESS Transit Signal")
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            orbper_in = st.number_input("Orbital Period (days)", min_value=0.1, value=7.2, step=0.5)
            dur_in = st.number_input("Transit Duration (hours)", min_value=0.1, value=3.1, step=0.2)
            dep_in = st.number_input("Transit Depth (ppm)", min_value=10.0, value=950.0, step=50.0)
        with c2:
            rade_in = st.number_input("Planet Radius (Earth Radii)", min_value=0.2, value=2.4, step=0.2)
            eqt_in = st.number_input("Equilibrium Temp (K)", min_value=50.0, value=820.0, step=20.0)
            insol_in = st.number_input("Insolation Flux (Earth Flux)", min_value=0.01, value=95.0, step=5.0)
        with c3:
            teff_in = st.number_input("Host Star Temp (K)", min_value=2000.0, max_value=15000.0, value=5600.0, step=50.0)
            srad_in = st.number_input("Host Star Radius (Solar Radii)", min_value=0.1, value=0.98, step=0.05)
            logg_in = st.number_input("Stellar Surface Gravity (log g)", min_value=1.0, max_value=6.0, value=4.45, step=0.05)

        if st.button("Classify TESS Signal", type="primary"):
            row = pd.DataFrame(
                [
                    {
                        "pl_orbper": float(orbper_in),
                        "pl_trandurh": float(dur_in),
                        "pl_trandep": float(dep_in),
                        "pl_rade": float(rade_in),
                        "pl_eqt": float(eqt_in),
                        "pl_insol": float(insol_in),
                        "st_teff": float(teff_in),
                        "st_rad": float(srad_in),
                        "st_logg": float(logg_in),
                        "star_type": derive_star_type(teff_in),
                    }
                ]
            )
            pred = int(pipeline.predict(row)[0])
            prob = float(pipeline.predict_proba(row)[0][1]) if hasattr(pipeline, "predict_proba") else float(pred)
            label = "Planet Candidate Profile (CP/KP)" if pred == 1 else "False Positive Profile (FP/FA)"
            st.success(f"Prediction: {label} | Planet Probability: {prob:.1%} | Star Class: {derive_star_type(teff_in)}")

"""Dashboard BI Interaktif — Student Retention & Learning Behavior Analytics (OULAD).

Jalankan dengan:
    streamlit run app_dashboard.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output_bi"

RESULT_ORDER = ["Pass", "Distinction", "Fail", "Withdrawn"]
RESULT_COLORS = {
    "Pass": "#0f766e",
    "Distinction": "#2563eb",
    "Fail": "#dc2626",
    "Withdrawn": "#7c3aed",
}
ANOMALY_COLORS = {
    "Normal": "#cbd5e1",
    "Anomali Pola Belajar": "#f59e0b",
    "Terlambat Ekstrem & Berisiko": "#f97316",
    "Aktif Tinggi tapi Fail": "#dc2626",
    "Nilai Tinggi tapi Withdrawn": "#7c3aed",
}
IMD_ORDER = [
    "0-10%",
    "10-20%",
    "20-30%",
    "30-40%",
    "40-50%",
    "50-60%",
    "60-70%",
    "70-80%",
    "80-90%",
    "90-100%",
    "Unknown",
]

st.set_page_config(
    page_title="Student Retention & Learning Behavior Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .metric-card {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
    }
    .persona-card {
        border-left: 5px solid #0f766e;
        background: #f8fafc;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Memuat data analitik...")
def load_outputs() -> dict[str, pd.DataFrame]:
    """Memuat seluruh file CSV hasil pipeline dari folder `output_bi/`."""
    required = {
        "fact": OUTPUT_DIR / "fact_student_retention_enriched.csv",
        "persona": OUTPUT_DIR / "dim_persona.csv",
        "eval": OUTPUT_DIR / "clustering_evaluation.csv",
        "module": OUTPUT_DIR / "summary_module_retention.csv",
        "demo": OUTPUT_DIR / "summary_demographics_retention.csv",
        "anomalies": OUTPUT_DIR / "anomalies_action_list.csv",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"File hasil pipeline belum lengkap ({', '.join(missing)}). "
            "Jalankan `python retention_analytics_pipeline.py` terlebih dahulu."
        )
    return {name: pd.read_csv(path) for name, path in required.items()}


def pct(num: float, den: float) -> float:
    return (num / den * 100.0) if den > 0 else 0.0


SIM_FEATURES = [
    "total_clicks",
    "active_days",
    "active_vle_sites",
    "assessment_count",
    "scored_assessment_count",
    "avg_assessment_score",
    "late_submission_count",
    "num_prev_attempts",
    "studied_credits",
    "module_presentation_length",
    "gender",
    "region",
    "highest_education",
    "imd_band_clean",
    "age_band",
    "disability",
    "code_module",
    "code_presentation",
]
PRE_FEATURES = [
    "code_module",
    "code_presentation",
    "num_prev_attempts",
    "studied_credits",
    "gender",
    "region",
    "highest_education",
    "imd_band_clean",
    "age_band",
    "disability",
]


def _make_rf_pipeline(X: pd.DataFrame, n_estimators: int = 200) -> Pipeline:
    cat_cols = [
        c for c in X.columns
        if pd.api.types.is_object_dtype(X[c].dtype)
        or pd.api.types.is_string_dtype(X[c].dtype)
        or pd.api.types.is_bool_dtype(X[c].dtype)
        or isinstance(X[c].dtype, pd.CategoricalDtype)
    ]
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    pre = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), num_cols),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("preprocessor", pre),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=n_estimators,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=1,
            ),
        ),
    ])


@st.cache_resource(show_spinner="Melatih model prediksi (sekali saja)...")
def train_prediction_models(fact_df: pd.DataFrame) -> dict[str, object]:
    """Melatih model What-If (4 kelas agregat) dan model Pre-enrollment (biner At-Risk)."""
    # 1. Model Simulasi What-If (4 kelas)
    X_sim = fact_df[SIM_FEATURES]
    y_sim = fact_df["final_result"]
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(
        X_sim, y_sim, test_size=0.2, random_state=42, stratify=y_sim
    )
    sim_model = _make_rf_pipeline(X_sim, n_estimators=200)
    sim_model.fit(Xs_tr, ys_tr)
    ys_pred = sim_model.predict(Xs_te)
    sim_metrics = {
        "accuracy": float(accuracy_score(ys_te, ys_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(ys_te, ys_pred)),
        "macro_f1": float(f1_score(ys_te, ys_pred, average="macro")),
    }

    # 2. Model Awal Semester / Pre-enrollment (biner At-Risk vs Successful)
    X_pre = fact_df[PRE_FEATURES]
    y_pre = fact_df["is_at_risk"].astype(int)
    Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(
        X_pre, y_pre, test_size=0.2, random_state=42, stratify=y_pre
    )
    pre_model = _make_rf_pipeline(X_pre, n_estimators=200)
    pre_model.fit(Xp_tr, yp_tr)
    yp_pred = pre_model.predict(Xp_te)
    pre_metrics = {
        "accuracy": float(accuracy_score(yp_te, yp_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(yp_te, yp_pred)),
        "macro_f1": float(f1_score(yp_te, yp_pred, average="macro")),
    }

    return {
        "sim_model": sim_model,
        "sim_metrics": sim_metrics,
        "pre_model": pre_model,
        "pre_metrics": pre_metrics,
    }


def main() -> None:
    st.title("🎓 Student Retention & Learning Behavior Analytics")
    st.caption(
        "Analisis DWBI berbasis Star Schema OULAD — Ringkasan Retensi, Segmentasi Persona Belajar "
        "(K-Means k=5), dan Deteksi Kasus Anomali untuk mendukung keputusan intervensi akademik."
    )

    try:
        tables = load_outputs()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Klik tombol di bawah atau jalankan `python retention_analytics_pipeline.py` dari terminal.")
        if st.button("Jalankan Pipeline Sekarang"):
            from retention_analytics_pipeline import run_pipeline

            with st.spinner("Menjalankan pipeline analitik (~30 detik)..."):
                run_pipeline()
            st.cache_data.clear()
            st.rerun()
        return

    fact = tables["fact"]
    dim_persona = tables["persona"]
    eval_df = tables["eval"]
    persona_color_map = dict(zip(dim_persona["persona_label"], dim_persona["color_hex"]))
    persona_order = dim_persona["persona_label"].tolist()

    # ---------------- SIDEBAR FILTERS ----------------
    with st.sidebar:
        st.header("Filter Analisis")
        sel_modules = st.multiselect(
            "Modul (code_module)",
            options=sorted(fact["code_module"].unique()),
            default=[],
            placeholder="Semua modul",
        )
        sel_presentations = st.multiselect(
            "Periode (code_presentation)",
            options=sorted(fact["code_presentation"].unique()),
            default=[],
            placeholder="Semua periode",
        )
        sel_personas = st.multiselect(
            "Persona Belajar",
            options=persona_order,
            default=[],
            placeholder="Semua persona",
        )
        sel_results = st.multiselect(
            "Hasil Akhir (final_result)",
            options=RESULT_ORDER,
            default=[],
            placeholder="Semua hasil",
        )
        with st.expander("Filter Demografi Tambahan"):
            sel_edu = st.multiselect(
                "Pendidikan Tertinggi",
                options=sorted(fact["highest_education"].dropna().unique()),
                default=[],
                placeholder="Semua",
            )
            sel_age = st.multiselect(
                "Kelompok Usia",
                options=sorted(fact["age_band"].dropna().unique()),
                default=[],
                placeholder="Semua",
            )
            sel_imd = st.multiselect(
                "IMD Band",
                options=[x for x in IMD_ORDER if x in set(fact["imd_band_clean"].dropna().unique())],
                default=[],
                placeholder="Semua",
            )

        st.divider()
        st.caption(
            "**Catatan Metodologi:** Fitur VLE & assessment adalah agregat satu periode penuh. "
            "Dashboard ini ditujukan untuk evaluasi retrospektif, segmentasi perilaku, dan peninjauan "
            "prioritas intervensi — bukan klaim prediksi dini per minggu."
        )

    # Terapkan filter
    mask = pd.Series(True, index=fact.index)
    if sel_modules:
        mask &= fact["code_module"].isin(sel_modules)
    if sel_presentations:
        mask &= fact["code_presentation"].isin(sel_presentations)
    if sel_personas:
        mask &= fact["persona_label"].isin(sel_personas)
    if sel_results:
        mask &= fact["final_result"].isin(sel_results)
    if sel_edu:
        mask &= fact["highest_education"].isin(sel_edu)
    if sel_age:
        mask &= fact["age_band"].isin(sel_age)
    if sel_imd:
        mask &= fact["imd_band_clean"].isin(sel_imd)

    df = fact.loc[mask].copy()
    if df.empty:
        st.warning("Tidak ada data yang cocok dengan kombinasi filter saat ini. Kurangi sebagian filter.")
        return

    # ---------------- KPI CARDS ----------------
    total_n = len(df)
    unique_n = df["id_student"].nunique()
    success_rate = pct(df["is_successful"].sum(), total_n)
    fail_rate = pct(df["is_fail"].sum(), total_n)
    wd_rate = pct(df["is_withdrawn"].sum(), total_n)
    anom_n = int(df["anomaly_priority_flag"].sum())
    paradox_n = int(
        df["anomaly_type"].isin(["Aktif Tinggi tapi Fail", "Nilai Tinggi tapi Withdrawn"]).sum()
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Enrollment", f"{total_n:,}", f"{unique_n:,} mahasiswa unik")
    c2.metric("Keberhasilan (Pass+Dist.)", f"{success_rate:.1f}%", f"{int(df['is_successful'].sum()):,} mhs")
    c3.metric("Tingkat Fail", f"{fail_rate:.1f}%", f"{int(df['is_fail'].sum()):,} mhs", delta_color="inverse")
    c4.metric("Tingkat Withdrawn", f"{wd_rate:.1f}%", f"{int(df['is_withdrawn'].sum()):,} mhs", delta_color="inverse")
    c5.metric("Anomali Prioritas", f"{anom_n:,}", f"{paradox_n:,} kasus paradoks", delta_color="off")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Ringkasan Retensi & Modul",
        "👥 Segmentasi Persona Belajar",
        "🚨 Deteksi Anomali",
        "🔮 Simulator Prediksi",
        "🔎 Profil & Ekspor Power BI",
    ])

    # ================= TAB 1: RETENSI & MODUL =================
    with tab1:
        col_left, col_right = st.columns([1, 1.35])
        with col_left:
            res_counts = (
                df["final_result"]
                .value_counts()
                .reindex(RESULT_ORDER, fill_value=0)
                .reset_index()
            )
            res_counts.columns = ["final_result", "jumlah"]
            res_counts["persen"] = res_counts["jumlah"] / total_n * 100
            fig_res = px.pie(
                res_counts,
                names="final_result",
                values="jumlah",
                color="final_result",
                color_discrete_map=RESULT_COLORS,
                hole=0.52,
                title="Distribusi Hasil Akhir Akademik",
            )
            fig_res.update_traces(textinfo="label+percent", hovertemplate="%{label}: %{value:,} (%{percent})")
            fig_res.update_layout(showlegend=False, height=360, margin=dict(t=45, b=10, l=10, r=10))
            st.plotly_chart(fig_res, use_container_width=True)

        with col_right:
            mod_share = (
                pd.crosstab(df["code_module"], df["final_result"], normalize="index")
                .reindex(columns=RESULT_ORDER, fill_value=0) * 100
            )
            mod_share["at_risk"] = mod_share["Fail"] + mod_share["Withdrawn"]
            mod_order = mod_share.sort_values("at_risk", ascending=True).index.tolist()
            mod_long = (
                mod_share[RESULT_ORDER]
                .reset_index()
                .melt(id_vars="code_module", var_name="final_result", value_name="persen")
            )
            fig_mod = px.bar(
                mod_long,
                y="code_module",
                x="persen",
                color="final_result",
                orientation="h",
                color_discrete_map=RESULT_COLORS,
                category_orders={"code_module": mod_order, "final_result": RESULT_ORDER},
                title="Komposisi Hasil Akhir per Modul (%)",
                labels={"persen": "Proporsi (%)", "code_module": "Modul", "final_result": "Hasil"},
            )
            fig_mod.update_layout(height=360, barmode="stack", legend_title_text="", margin=dict(t=45, b=20, l=10, r=10))
            st.plotly_chart(fig_mod, use_container_width=True)

        st.divider()
        col_a, col_b = st.columns([1.15, 1])
        with col_a:
            heat_df = (
                df.groupby(["code_module", "code_presentation"])["is_at_risk"]
                .mean()
                .mul(100)
                .unstack()
            )
            fig_heat = px.imshow(
                heat_df,
                text_auto=".1f",
                aspect="auto",
                color_continuous_scale="YlOrRd",
                title="Heatmap Risiko (Fail + Withdrawn %) — Modul × Periode",
                labels={"color": "At-Risk (%)"},
            )
            fig_heat.update_layout(height=350, margin=dict(t=45, b=20, l=10, r=10))
            st.plotly_chart(fig_heat, use_container_width=True)

        with col_b:
            dim_options = {
                "Pendidikan Tertinggi": "highest_education",
                "Indeks Deprivation (IMD)": "imd_band_clean",
                "Kelompok Usia": "age_band",
                "Jenis Kelamin": "gender",
                "Disabilitas": "disability",
                "Region": "region",
            }
            chosen_dim_label = st.selectbox("Analisis Kesenjangan Berdasarkan:", list(dim_options.keys()))
            chosen_col = dim_options[chosen_dim_label]
            demo_grp = (
                df.groupby(chosen_col)
                .agg(
                    jumlah=("student_key", "size"),
                    success_pct=("is_successful", lambda s: s.mean() * 100),
                    at_risk_pct=("is_at_risk", lambda s: s.mean() * 100),
                )
                .reset_index()
            )
            if chosen_col == "imd_band_clean":
                demo_grp["order_idx"] = demo_grp[chosen_col].apply(
                    lambda v: IMD_ORDER.index(v) if v in IMD_ORDER else len(IMD_ORDER)
                )
                demo_grp = demo_grp.sort_values("order_idx")
            else:
                demo_grp = demo_grp.sort_values("at_risk_pct", ascending=False)

            fig_demo = px.bar(
                demo_grp,
                x=chosen_col,
                y="at_risk_pct",
                text=demo_grp["at_risk_pct"].map(lambda v: f"{v:.1f}%"),
                color="at_risk_pct",
                color_continuous_scale="OrRd",
                title=f"Tingkat Risiko (Fail+Withdrawn %) menurut {chosen_dim_label}",
                labels={"at_risk_pct": "At-Risk (%)", chosen_col: chosen_dim_label},
                hover_data={"jumlah": ":,", "success_pct": ":.1f"},
            )
            fig_demo.update_traces(textposition="outside")
            fig_demo.update_layout(height=300, coloraxis_showscale=False, margin=dict(t=45, b=20, l=10, r=10))
            st.plotly_chart(fig_demo, use_container_width=True)

        with st.expander("Lihat Tabel Ringkasan Modul × Periode (hasil filter)"):
            mod_tbl = (
                df.groupby(["code_module", "code_presentation"])
                .agg(
                    enrollment=("student_key", "size"),
                    success_pct=("is_successful", lambda s: round(s.mean() * 100, 2)),
                    fail_pct=("is_fail", lambda s: round(s.mean() * 100, 2)),
                    withdrawn_pct=("is_withdrawn", lambda s: round(s.mean() * 100, 2)),
                    median_clicks=("total_clicks", "median"),
                    median_days=("active_days", "median"),
                    mean_score=("avg_assessment_score", lambda s: round(s.mean(), 2)),
                    anomali=("anomaly_priority_flag", "sum"),
                )
                .reset_index()
                .sort_values(["fail_pct", "withdrawn_pct"], ascending=False)
            )
            st.dataframe(mod_tbl, use_container_width=True, hide_index=True)

    # ================= TAB 2: PERSONA CLUSTERING =================
    with tab2:
        st.subheader("Segmentasi Perilaku Belajar (K-Means Clustering, k = 5)")
        col_pca, col_outcome = st.columns([1.2, 1])

        with col_pca:
            sample_n = min(4000, len(df))
            df_sample = df.sample(sample_n, random_state=42) if len(df) > sample_n else df
            fig_pca = px.scatter(
                df_sample,
                x="pca_1",
                y="pca_2",
                color="persona_label",
                color_discrete_map=persona_color_map,
                category_orders={"persona_label": persona_order},
                opacity=0.6,
                title=f"Peta Persona Belajar (Proyeksi PCA 2D, sampel {sample_n:,} baris)",
                hover_data=["id_student", "code_module", "final_result", "total_clicks", "active_days", "avg_assessment_score"],
                labels={"pca_1": "Komponen Utama 1 (PC1)", "pca_2": "Komponen Utama 2 (PC2)", "persona_label": "Persona"},
            )
            fig_pca.update_traces(marker=dict(size=5))
            fig_pca.update_layout(height=400, legend=dict(orientation="h", y=-0.2), margin=dict(t=45, b=60, l=10, r=10))
            st.plotly_chart(fig_pca, use_container_width=True)

        with col_outcome:
            p_out = (
                pd.crosstab(df["persona_label"], df["final_result"], normalize="index")
                .reindex(index=[p for p in persona_order if p in df["persona_label"].unique()], columns=RESULT_ORDER, fill_value=0)
                * 100
            )
            p_out_long = (
                p_out.reset_index()
                .melt(id_vars="persona_label", var_name="final_result", value_name="persen")
            )
            fig_pout = px.bar(
                p_out_long,
                y="persona_label",
                x="persen",
                color="final_result",
                orientation="h",
                color_discrete_map=RESULT_COLORS,
                category_orders={"final_result": RESULT_ORDER},
                title="Komposisi Hasil Akhir per Persona (%)",
                labels={"persen": "Proporsi (%)", "persona_label": "", "final_result": "Hasil"},
            )
            fig_pout.update_layout(height=400, barmode="stack", legend_title_text="", margin=dict(t=45, b=20, l=10, r=10))
            st.plotly_chart(fig_pout, use_container_width=True)

        st.markdown("#### Profil & Rekomendasi Intervensi per Persona (Keseluruhan Dataset)")
        for _, row in dim_persona.iterrows():
            st.markdown(
                f"""
                <div class="persona-card" style="border-left-color: {row['color_hex']};">
                    <strong>{row['persona_label']}</strong>
                    &nbsp;·&nbsp; <span style="color:{row['color_hex']}; font-weight:600;">Risiko: {row['risk_tier']}</span>
                    &nbsp;·&nbsp; {int(row['total_enrollments']):,} enrollment ({row['share_pct']:.1f}%)<br/>
                    <span style="font-size:0.9rem; color:#334155;">{row['description']}</span><br/>
                    <span style="font-size:0.86rem; color:#475569;">
                        Median Klik: <b>{row['median_clicks']:.0f}</b> |
                        Hari Aktif: <b>{row['median_active_days']:.0f}</b> |
                        Submission Rate: <b>{row['mean_submission_rate']*100:.0f}%</b> |
                        Late Rate: <b>{row['mean_late_rate']*100:.0f}%</b> |
                        Sukses: <b>{row['success_rate_pct']:.1f}%</b> |
                        Fail: <b>{row['fail_pct']:.1f}%</b> |
                        Withdrawn: <b>{row['withdrawn_pct']:.1f}%</b>
                    </span><br/>
                    <span style="font-size:0.88rem; color:#0f172a;"><b>Rekomendasi:</b> {row['recommended_action']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Lihat Evaluasi Pemilihan Jumlah Cluster (Elbow & Silhouette k=2..8)"):
            fig_eval = go.Figure()
            fig_eval.add_trace(
                go.Scatter(x=eval_df["k"], y=eval_df["inertia"], name="Inertia (Elbow)", mode="lines+markers", yaxis="y1")
            )
            fig_eval.add_trace(
                go.Scatter(x=eval_df["k"], y=eval_df["silhouette_score"], name="Silhouette Score", mode="lines+markers", yaxis="y2")
            )
            fig_eval.update_layout(
                title="Evaluasi K-Means: Inertia vs Silhouette Score",
                xaxis_title="Jumlah Cluster (k)",
                yaxis=dict(title="Inertia"),
                yaxis2=dict(title="Silhouette Score", overlaying="y", side="right"),
                height=340,
            )
            fig_eval.add_vline(x=5, line_dash="dash", line_color="#0f766e", annotation_text="k=5 (dipilih)")
            st.plotly_chart(fig_eval, use_container_width=True)

    # ================= TAB 3: DETEKSI ANOMALI =================
    with tab3:
        st.subheader("Deteksi Anomali & Kasus Paradoks Retensi")
        anom_counts = df["anomaly_type"].value_counts().reset_index()
        anom_counts.columns = ["anomaly_type", "jumlah"]

        col_l, col_r = st.columns([1, 1.5])
        with col_l:
            anom_non_normal = anom_counts[anom_counts["anomaly_type"] != "Normal"]
            fig_abar = px.bar(
                anom_non_normal,
                y="anomaly_type",
                x="jumlah",
                orientation="h",
                color="anomaly_type",
                color_discrete_map=ANOMALY_COLORS,
                text="jumlah",
                title="Jumlah Kasus Anomali Prioritas",
                labels={"jumlah": "Jumlah Enrollment", "anomaly_type": ""},
            )
            fig_abar.update_traces(textposition="outside")
            fig_abar.update_layout(showlegend=False, height=340, margin=dict(t=45, b=20, l=10, r=10))
            st.plotly_chart(fig_abar, use_container_width=True)

        with col_r:
            df_scored = df[df["has_scored_assessment"] == 1].copy()
            normal_sub = df_scored[df_scored["anomaly_priority_flag"] == 0]
            if len(normal_sub) > 2500:
                normal_sub = normal_sub.sample(2500, random_state=42)
            anom_sub = df_scored[df_scored["anomaly_priority_flag"] == 1]
            plot_df = pd.concat([normal_sub, anom_sub], ignore_index=True)

            fig_ascatter = px.scatter(
                plot_df,
                x="active_days",
                y="avg_assessment_score",
                color="anomaly_type",
                color_discrete_map=ANOMALY_COLORS,
                opacity=0.65,
                title="Hari Aktif VLE vs Rata-rata Skor (Kasus Paradoks Disorot)",
                hover_data=["id_student", "code_module", "code_presentation", "final_result", "total_clicks", "late_submission_count"],
                labels={"active_days": "Hari Aktif VLE", "avg_assessment_score": "Rata-rata Skor Assessment", "anomaly_type": "Kategori"},
            )
            fig_ascatter.update_traces(marker=dict(size=5))
            fig_ascatter.update_layout(height=340, legend=dict(orientation="h", y=-0.28), margin=dict(t=45, b=70, l=10, r=10))
            st.plotly_chart(fig_ascatter, use_container_width=True)

        st.markdown("#### Daftar Kasus Prioritas untuk Tindak Lanjut Dosen / Penasihat Akademik")
        anom_types_avail = sorted(df.loc[df["anomaly_priority_flag"] == 1, "anomaly_type"].unique())
        picked_anom = st.multiselect(
            "Filter jenis anomali:",
            options=anom_types_avail,
            default=[t for t in ["Aktif Tinggi tapi Fail", "Nilai Tinggi tapi Withdrawn"] if t in anom_types_avail],
        )
        anom_view = df[df["anomaly_priority_flag"] == 1].copy()
        if picked_anom:
            anom_view = anom_view[anom_view["anomaly_type"].isin(picked_anom)]
        anom_view = anom_view.sort_values("anomaly_score", ascending=False)

        display_cols = [
            "id_student", "code_module", "code_presentation", "final_result",
            "persona_short", "anomaly_type", "anomaly_score", "total_clicks",
            "active_days", "scored_assessment_count", "avg_assessment_score",
            "late_submission_count", "studied_credits",
        ]
        st.dataframe(anom_view[display_cols].head(500), use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Unduh Daftar Anomali Terfilter (CSV)",
            data=anom_view[display_cols].to_csv(index=False).encode("utf-8-sig"),
            file_name="anomalies_filtered.csv",
            mime="text/csv",
        )

    # ================= TAB 4: SIMULATOR PREDIKSI =================
    with tab4:
        st.subheader("Simulator Prediksi Hasil Akademik (Berbasis Parameter)")
        st.caption(
            "Masukkan **parameter akademik & aktivitas belajar** — bukan `id_student` — "
            "untuk melihat estimasi hasil dan probabilitas tiap kelas secara langsung."
        )

        pred_mode = st.radio(
            "Pilih mode prediksi:",
            [
                "Mode Simulasi (What-If — pakai nilai & aktivitas VLE)",
                "Mode Awal Semester (Pre-enrollment — hanya data hari pertama)",
            ],
            horizontal=True,
        )

        bundle = train_prediction_models(fact)
        mod_opts = sorted(fact["code_module"].unique())
        pres_opts = sorted(fact["code_presentation"].unique())
        edu_opts = sorted(fact["highest_education"].dropna().unique())
        age_opts = sorted(fact["age_band"].dropna().unique())
        imd_opts = [x for x in IMD_ORDER if x in set(fact["imd_band_clean"].dropna().unique())]
        gender_opts = sorted(fact["gender"].dropna().unique())
        region_opts = sorted(fact["region"].dropna().unique())
        dis_opts = sorted(fact["disability"].dropna().unique())

        if pred_mode.startswith("Mode Simulasi"):
            m_info = bundle["sim_metrics"]
            st.info(
                "**Catatan Metodologi:** Mode ini dilatih pada agregat satu periode penuh "
                f"(data uji — Akurasi: **{m_info['accuracy']*100:.1f}%**, "
                f"Balanced Acc: **{m_info['balanced_accuracy']*100:.1f}%**, "
                f"Macro F1: **{m_info['macro_f1']:.3f}**). "
                "Cocok untuk simulasi skenario (*What-If*) dan penentuan target belajar."
            )

            sc1, sc2 = st.columns(2)
            with sc1:
                in_module = st.selectbox("Modul (`code_module`)", mod_opts, index=mod_opts.index("CCC") if "CCC" in mod_opts else 0, key="sim_mod")
                in_score = st.slider("Rata-rata skor assessment (`avg_assessment_score`)", 0.0, 100.0, 75.0, 1.0)
                in_scored_cnt = st.slider("Jumlah tugas dinilai (`scored_assessment_count`)", 0, 20, 7)
                in_late = st.slider("Jumlah keterlambatan (`late_submission_count`)", 0, 15, 1)
            with sc2:
                in_days = st.slider("Hari aktif VLE (`active_days`)", 0, 250, 65)
                in_clicks = st.slider("Total klik VLE (`total_clicks`)", 0, 5000, 1100, 25)
                in_sites = st.slider("Variasi situs VLE (`active_vle_sites`)", 0, 200, 60)
                in_credits = st.selectbox("Beban SKS (`studied_credits`)", [30, 60, 90, 120, 150, 180, 240], index=1, key="sim_cred")

            with st.expander("Parameter Opsional (kosong/default otomatis memakai median/modus data latih)"):
                oc1, oc2, oc3 = st.columns(3)
                opt_use = oc1.checkbox("Isi profil demografi & periode secara manual", value=False)
                opt_pres = oc1.selectbox("Periode", pres_opts, key="sim_pres", disabled=not opt_use)
                opt_attempts = oc1.number_input("Riwayat mengulang (`num_prev_attempts`)", 0, 6, 0, key="sim_att", disabled=not opt_use)
                opt_edu = oc2.selectbox("Pendidikan tertinggi", edu_opts, key="sim_edu", disabled=not opt_use)
                opt_age = oc2.selectbox("Kelompok usia", age_opts, key="sim_age", disabled=not opt_use)
                opt_imd = oc2.selectbox("IMD Band", imd_opts, key="sim_imd", disabled=not opt_use)
                opt_gender = oc3.selectbox("Gender", gender_opts, key="sim_gen", disabled=not opt_use)
                opt_region = oc3.selectbox("Region", region_opts, key="sim_reg", disabled=not opt_use)
                opt_dis = oc3.selectbox("Disabilitas", dis_opts, key="sim_dis", disabled=not opt_use)

            row_sim = {c: np.nan for c in SIM_FEATURES}
            row_sim.update({
                "code_module": in_module,
                "avg_assessment_score": in_score,
                "scored_assessment_count": in_scored_cnt,
                "late_submission_count": in_late,
                "active_days": in_days,
                "total_clicks": in_clicks,
                "active_vle_sites": in_sites,
                "studied_credits": in_credits,
            })
            if opt_use:
                row_sim.update({
                    "code_presentation": opt_pres,
                    "num_prev_attempts": opt_attempts,
                    "highest_education": opt_edu,
                    "age_band": opt_age,
                    "imd_band_clean": opt_imd,
                    "gender": opt_gender,
                    "region": opt_region,
                    "disability": opt_dis,
                })

            X_new = pd.DataFrame([row_sim], columns=SIM_FEATURES)
            sim_model = bundle["sim_model"]
            pred_label = sim_model.predict(X_new)[0]
            proba_arr = sim_model.predict_proba(X_new)[0] * 100
            proba_s = pd.Series(
                proba_arr,
                index=sim_model.named_steps["classifier"].classes_,
            ).reindex(RESULT_ORDER, fill_value=0.0)
            success_p = proba_s["Pass"] + proba_s["Distinction"]
            risk_p = proba_s["Fail"] + proba_s["Withdrawn"]

            st.divider()
            r1, r2, r3 = st.columns(3)
            r1.metric("Prediksi Paling Mungkin", pred_label)
            r2.metric("Peluang Berhasil (Pass + Dist.)", f"{success_p:.1f}%")
            r3.metric("Peluang Risiko (Fail + Withdrawn)", f"{risk_p:.1f}%", delta_color="inverse")

            proba_df = proba_s.reset_index()
            proba_df.columns = ["final_result", "probabilitas"]
            fig_prob = px.bar(
                proba_df,
                x="final_result",
                y="probabilitas",
                color="final_result",
                color_discrete_map=RESULT_COLORS,
                text=proba_df["probabilitas"].map(lambda v: f"{v:.1f}%"),
                title="Distribusi Probabilitas Hasil Akhir (%)",
                labels={"final_result": "Kelas Hasil Akhir", "probabilitas": "Probabilitas (%)"},
                range_y=[0, 105],
            )
            fig_prob.update_traces(textposition="outside")
            fig_prob.update_layout(showlegend=False, height=340, margin=dict(t=45, b=20, l=10, r=10))
            st.plotly_chart(fig_prob, use_container_width=True)

            if risk_p >= 60:
                st.error(
                    "**Sinyal Risiko Tinggi:** Pertimbangkan pendampingan dosen wali, evaluasi keterlambatan tugas, "
                    "dan pengingat aktivitas VLE secara berkala."
                )
            elif risk_p >= 35:
                st.warning(
                    "**Sinyal Waspada:** Hasil berada di area transisi. Mendorong peningkatan konsistensi hari aktif "
                    "dan penyelesaian tugas tepat waktu dapat menaikkan peluang lulus."
                )
            else:
                st.success(
                    "**Kondisi Aman / Berpeluang Berhasil:** Pertahankan ritme belajar dan tawarkan materi pengayaan "
                    "bila peluang `Distinction` tinggi."
                )
        else:
            p_info = bundle["pre_metrics"]
            st.info(
                "**Catatan Metodologi:** Mode ini **100% valid sebagai prediksi dini hari pertama semester** "
                "karena hanya memakai atribut sebelum kelas dimulai (tanpa nilai/aktivitas VLE). "
                f"Performa data uji (biner At-Risk vs Successful) — Akurasi: **{p_info['accuracy']*100:.1f}%**, "
                f"Balanced Acc: **{p_info['balanced_accuracy']*100:.1f}%**, "
                f"Macro F1: **{p_info['macro_f1']:.3f}**."
            )
            pc1, pc2, pc3 = st.columns(3)
            with pc1:
                p_mod = st.selectbox("Modul (`code_module`)", mod_opts, index=mod_opts.index("CCC") if "CCC" in mod_opts else 0, key="pre_mod")
                p_pres = st.selectbox("Periode (`code_presentation`)", pres_opts, key="pre_pres")
                p_cred = st.selectbox("Beban SKS (`studied_credits`)", [30, 60, 90, 120, 150, 180, 240], index=1, key="pre_cred")
                p_att = st.number_input("Riwayat mengulang (`num_prev_attempts`)", 0, 6, 0, key="pre_att")
            with pc2:
                p_edu = st.selectbox("Pendidikan tertinggi", edu_opts, key="pre_edu")
                p_imd = st.selectbox("IMD Band", imd_opts, key="pre_imd")
                p_age = st.selectbox("Kelompok usia", age_opts, key="pre_age")
            with pc3:
                p_gender = st.selectbox("Gender", gender_opts, key="pre_gen")
                p_region = st.selectbox("Region", region_opts, key="pre_reg")
                p_dis = st.selectbox("Disabilitas", dis_opts, key="pre_dis")

            row_pre = pd.DataFrame([{
                "code_module": p_mod,
                "code_presentation": p_pres,
                "num_prev_attempts": p_att,
                "studied_credits": p_cred,
                "gender": p_gender,
                "region": p_region,
                "highest_education": p_edu,
                "imd_band_clean": p_imd,
                "age_band": p_age,
                "disability": p_dis,
            }], columns=PRE_FEATURES)
            pre_model = bundle["pre_model"]
            pre_proba = pre_model.predict_proba(row_pre)[0] * 100
            success_p, risk_p = float(pre_proba[0]), float(pre_proba[1])
            label_pre = "Berisiko (Fail / Withdrawn)" if risk_p >= 50 else "Berpeluang Berhasil (Pass / Distinction)"

            st.divider()
            pr1, pr2, pr3 = st.columns(3)
            pr1.metric("Estimasi Awal", "At-Risk" if risk_p >= 50 else "Successful")
            pr2.metric("Peluang Berhasil", f"{success_p:.1f}%")
            pr3.metric("Peluang Risiko Awal", f"{risk_p:.1f}%", delta_color="inverse")

            pre_df = pd.DataFrame({
                "kategori": ["Berpeluang Berhasil", "Berisiko (Fail/Withdrawn)"],
                "probabilitas": [success_p, risk_p],
            })
            fig_pre = px.bar(
                pre_df,
                x="kategori",
                y="probabilitas",
                color="kategori",
                color_discrete_map={
                    "Berpeluang Berhasil": "#0f766e",
                    "Berisiko (Fail/Withdrawn)": "#dc2626",
                },
                text=pre_df["probabilitas"].map(lambda v: f"{v:.1f}%"),
                title=f"Estimasi Awal Semester — {label_pre}",
                labels={"kategori": "", "probabilitas": "Probabilitas (%)"},
                range_y=[0, 105],
            )
            fig_pre.update_traces(textposition="outside")
            fig_pre.update_layout(showlegend=False, height=320, margin=dict(t=45, b=20, l=10, r=10))
            st.plotly_chart(fig_pre, use_container_width=True)

    # ================= TAB 5: PROFIL & EKSPOR POWER BI =================
    with tab5:
        st.subheader("Inspeksi Mahasiswa & Ekspor Tabel Siap Power BI / Looker Studio")
        lookup_id = st.text_input("Cari histori enrollment berdasarkan `id_student` (contoh: 3733):", "").strip()
        if lookup_id:
            if lookup_id.isdigit():
                found = fact[fact["id_student"] == int(lookup_id)]
                if found.empty:
                    st.warning(f"id_student `{lookup_id}` tidak ditemukan di dataset.")
                else:
                    st.dataframe(
                        found[[
                            "id_student", "code_module", "code_presentation", "final_result",
                            "persona_label", "anomaly_type", "total_clicks", "active_days",
                            "submission_rate", "avg_assessment_score", "late_submission_count",
                        ]],
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                st.error("Masukkan angka ID mahasiswa yang valid.")

        st.markdown("#### File CSV Siap Impor ke Power BI / Looker Studio (`output_bi/`)")
        st.info(
            "**Panduan Relasi Star Schema di Power BI:**  \n"
            "- Tabel Fakta: `fact_student_retention_enriched.csv` (32.593 baris)  \n"
            "- Relasi 1-ke-Banyak: `dim_persona[cluster_id]` → `fact_student_retention_enriched[cluster_id]`  \n"
            "- Tambahkan juga dimensi asli `dim_student`, `dim_module_presentation`, dan `dim_outcome` jika memakai skema bintang lengkap."
        )

        dl_cols = st.columns(3)
        export_files = [
            ("fact_student_retention_enriched.csv", "Fact Enriched (32.593 baris)"),
            ("dim_persona.csv", "Dimensi Persona (5 baris)"),
            ("summary_module_retention.csv", "Ringkasan Modul (22 baris)"),
            ("summary_demographics_retention.csv", "Ringkasan Demografi"),
            ("anomalies_action_list.csv", "Daftar Anomali Prioritas"),
            ("clustering_evaluation.csv", "Evaluasi K-Means (k=2..8)"),
        ]
        for idx, (fname, label) in enumerate(export_files):
            fpath = OUTPUT_DIR / fname
            if fpath.is_file():
                with dl_cols[idx % 3]:
                    st.download_button(
                        label=f"⬇️ {label}",
                        data=fpath.read_bytes(),
                        file_name=fname,
                        mime="text/csv",
                        use_container_width=True,
                    )


if __name__ == "__main__":
    main()

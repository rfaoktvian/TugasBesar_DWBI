"""Pipeline analitik Student Retention & Learning Behavior Analytics (OULAD Star Schema).

Menghasilkan:
- File CSV siap impor ke Power BI / Looker Studio / Streamlit di folder `output_bi/`
- Ringkasan KPI retensi, profil persona K-Means (k=5), dan deteksi anomali (IsolationForest + aturan paradoks)

Pemakaian:
    python retention_analytics_pipeline.py
"""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Dataset_OULAD"
DATA_ZIP = BASE_DIR / "Dataset_OULAD.zip"
OUTPUT_DIR = BASE_DIR / "output_bi"

RESULT_ORDER = ["Pass", "Distinction", "Fail", "Withdrawn"]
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
CLUSTER_FEATURE_COLS = [
    "log_total_clicks",
    "log_active_days",
    "log_active_vle_sites",
    "submission_rate",
    "score_for_clustering",
    "late_rate",
]
ANOMALY_FEATURE_COLS = [
    "log_total_clicks",
    "log_active_days",
    "log_active_vle_sites",
    "submission_rate",
    "score_for_clustering",
    "late_rate",
    "studied_credits",
]


def load_oulad_table(filename: str, base_dir: Path = BASE_DIR) -> pd.DataFrame:
    """Memuat satu tabel CSV dari folder `Dataset_OULAD/` atau arsip `Dataset_OULAD.zip`."""
    data_dir = base_dir / "Dataset_OULAD"
    data_zip = base_dir / "Dataset_OULAD.zip"

    extracted_file = data_dir / filename
    if extracted_file.is_file():
        return pd.read_csv(extracted_file)

    if data_zip.is_file():
        member_name = f"Dataset_OULAD/{filename}"
        with ZipFile(data_zip) as archive:
            if member_name not in archive.namelist():
                raise FileNotFoundError(
                    f"{filename} tidak ditemukan di {data_dir} maupun di {data_zip}."
                )
            return pd.read_csv(BytesIO(archive.read(member_name)))

    raise FileNotFoundError(
        f"Dataset tidak ditemukan. Letakkan Dataset_OULAD.zip atau folder Dataset_OULAD di {base_dir}."
    )


def load_and_integrate_star_schema(base_dir: Path = BASE_DIR) -> pd.DataFrame:
    """Mengintegrasikan 4 tabel star schema OULAD dengan validasi relasi."""
    students = load_oulad_table("dim_student.csv", base_dir)
    modules = load_oulad_table("dim_module_presentation.csv", base_dir)
    outcomes = load_oulad_table("dim_outcome.csv", base_dir)
    performance = load_oulad_table("fact_student_performance.csv", base_dir)

    df = (
        performance
        .merge(students, on="student_key", how="left", validate="many_to_one")
        .merge(modules, on="module_presentation_key", how="left", validate="many_to_one")
        .merge(outcomes, on="outcome_key", how="left", validate="many_to_one")
    )

    if df["final_result"].isna().any():
        raise ValueError("Ada baris fact_student_performance yang tidak memiliki pasangan outcome.")
    if df.duplicated(subset=["student_key", "module_presentation_key"]).any():
        raise ValueError("Ditemukan duplikasi grain (student_key, module_presentation_key).")

    # Pembersihan kecil pada kategori demografi untuk visualisasi BI yang rapi
    df["imd_band_clean"] = (
        df["imd_band"]
        .astype(str)
        .str.strip()
        .replace({"10-20": "10-20%", "?": "Unknown", "nan": "Unknown"})
    )
    df["semester_type"] = df["code_presentation"].str[-1].map(
        {"B": "Februari (B)", "J": "Oktober (J)"}
    ).fillna("Lainnya")
    df["cohort_year"] = df["code_presentation"].str[:4].astype(int)
    df["module_presentation_label"] = df["code_module"] + " - " + df["code_presentation"]

    return df


def engineer_behavior_features(df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan rasio perilaku belajar dan indikator retensi."""
    out = df.copy()
    out["has_vle_activity"] = (out["total_clicks"] > 0).astype(int)
    out["has_scored_assessment"] = (out["scored_assessment_count"] > 0).astype(int)

    out["submission_rate"] = np.where(
        out["assessment_count"] > 0,
        (out["scored_assessment_count"] / out["assessment_count"]).clip(0, 1),
        0.0,
    )
    out["clicks_per_day"] = np.where(
        out["active_days"] > 0,
        out["total_clicks"] / out["active_days"],
        0.0,
    )
    out["clicks_per_site"] = np.where(
        out["active_vle_sites"] > 0,
        out["total_clicks"] / out["active_vle_sites"],
        0.0,
    )
    out["late_rate"] = np.where(
        out["scored_assessment_count"] > 0,
        (out["late_submission_count"] / out["scored_assessment_count"]).clip(0, 1),
        0.0,
    )

    # Semua baris dengan avg_assessment_score NaN (6.750 baris) bertepatan dengan scored_assessment_count == 0
    out["score_for_clustering"] = out["avg_assessment_score"].fillna(0.0)

    out["log_total_clicks"] = np.log1p(out["total_clicks"].clip(lower=0))
    out["log_active_days"] = np.log1p(out["active_days"].clip(lower=0))
    out["log_active_vle_sites"] = np.log1p(out["active_vle_sites"].clip(lower=0))

    out["is_successful"] = out["final_result"].isin(["Pass", "Distinction"]).astype(int)
    out["is_fail"] = (out["final_result"] == "Fail").astype(int)
    out["is_withdrawn"] = (out["final_result"] == "Withdrawn").astype(int)
    out["is_at_risk"] = out["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    return out


def evaluate_kmeans(X_scaled: np.ndarray, k_range: range = range(2, 9)) -> pd.DataFrame:
    """Menghitung inertia (Elbow) dan silhouette score untuk rentang nilai k."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(
            X_scaled,
            labels,
            sample_size=min(5000, len(X_scaled)),
            random_state=42,
        )
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette_score": float(sil)})
    return pd.DataFrame(rows)


def assign_persona_metadata(cluster_stats: pd.DataFrame) -> dict[int, dict[str, str]]:
    """Menetapkan nama persona, deskripsi, warna, dan rekomendasi intervensi secara dinamis dari profil cluster."""
    remaining = set(cluster_stats.index.tolist())
    mapping: dict[int, dict[str, str]] = {}

    # 1. Pasif / Tidak Aktif VLE: median total_clicks paling rendah (umumnya 0)
    passive_id = int(cluster_stats.loc[list(remaining), "median_clicks"].idxmin())
    mapping[passive_id] = {
        "persona_label": "Pasif / Tidak Aktif VLE",
        "persona_short": "Pasif VLE",
        "risk_tier": "Sangat Tinggi",
        "color_hex": "#7f1d1d",
        "description": "Hampir tidak berinteraksi dengan VLE dan tidak memiliki tugas yang dinilai.",
        "recommended_action": (
            "Verifikasi status registrasi sejak minggu pertama, hubungi mahasiswa secara proaktif "
            "(onboarding reminder & cek kendala akses/administrasi)."
        ),
    }
    remaining.remove(passive_id)

    # 2. Dua cluster dengan late_rate tinggi → pisahkan yang berhasil vs berisiko
    late_candidates = cluster_stats.loc[list(remaining)].sort_values("mean_late_rate", ascending=False).head(2)
    late_ids = late_candidates.index.tolist()
    if cluster_stats.loc[late_ids[0], "success_rate_pct"] >= cluster_stats.loc[late_ids[1], "success_rate_pct"]:
        late_pass_id, late_risk_id = int(late_ids[0]), int(late_ids[1])
    else:
        late_pass_id, late_risk_id = int(late_ids[1]), int(late_ids[0])

    mapping[late_pass_id] = {
        "persona_label": "Aktif tapi Sering Terlambat",
        "persona_short": "Aktif Terlambat",
        "risk_tier": "Sedang",
        "color_hex": "#d97706",
        "description": "Cukup aktif dan mayoritas berhasil lulus, tetapi rasio keterlambatan tugas tinggi.",
        "recommended_action": (
            "Berikan pengingat deadline otomatis, panduan manajemen waktu, dan evaluasi beban tugas "
            "agar tidak bergeser ke risiko gagal."
        ),
    }
    mapping[late_risk_id] = {
        "persona_label": "Berisiko & Sering Terlambat",
        "persona_short": "Berisiko Terlambat",
        "risk_tier": "Tinggi",
        "color_hex": "#dc2626",
        "description": "Masih sempat mengumpulkan tugas namun sering terlambat dengan tingkat penyelesaian & kelulusan rendah.",
        "recommended_action": (
            "Prioritas bimbingan akademik & konseling beban studi; tawarkan klinik tugas dan opsi "
            "penyesuaian SKS/rencana belajar."
        ),
    }
    remaining.remove(late_pass_id)
    remaining.remove(late_risk_id)

    # 3. Dua cluster tersisa → Aktif & Disiplin vs Coba Sebentar lalu Berhenti
    left = cluster_stats.loc[list(remaining)].sort_values("success_rate_pct", ascending=False)
    active_id = int(left.index[0])
    dropout_id = int(left.index[1])

    mapping[active_id] = {
        "persona_label": "Aktif & Disiplin (Berprestasi)",
        "persona_short": "Aktif Disiplin",
        "risk_tier": "Rendah",
        "color_hex": "#0f766e",
        "description": "Sangat aktif di VLE, disiplin mengumpulkan tugas tepat waktu, dengan tingkat kelulusan tertinggi.",
        "recommended_action": (
            "Pertahankan keterlibatan melalui materi pengayaan, proyek tantangan, atau program "
            "peer-mentor untuk membantu mahasiswa di segmen berisiko."
        ),
    }
    mapping[dropout_id] = {
        "persona_label": "Coba Sebentar lalu Berhenti",
        "persona_short": "Berhenti Awal",
        "risk_tier": "Sangat Tinggi",
        "color_hex": "#9333ea",
        "description": "Sempat mengakses VLE beberapa hari di awal namun berhenti sebelum menyelesaikan tugas.",
        "recommended_action": (
            "Perkuat materi orientasi & pendampingan awal semester (check-in pasca-tugas pertama) "
            "untuk mencegah pelepasan dini."
        ),
    }
    return mapping


def run_clustering(df: pd.DataFrame, n_clusters: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Menjalankan evaluasi K-Means, segmentasi persona, dan proyeksi PCA 2D."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[CLUSTER_FEATURE_COLS].to_numpy())

    eval_df = evaluate_kmeans(X_scaled, k_range=range(2, 9))

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(X_scaled)

    out = df.copy()
    out["cluster_id"] = cluster_ids
    out["pca_1"] = pca_coords[:, 0].round(4)
    out["pca_2"] = pca_coords[:, 1].round(4)

    raw_stats = out.groupby("cluster_id").agg(
        total_enrollments=("student_key", "size"),
        median_clicks=("total_clicks", "median"),
        median_active_days=("active_days", "median"),
        median_active_vle_sites=("active_vle_sites", "median"),
        mean_submission_rate=("submission_rate", "mean"),
        mean_score_filled=("score_for_clustering", "mean"),
        mean_score_scored_only=("avg_assessment_score", "mean"),
        mean_late_rate=("late_rate", "mean"),
        mean_late_count=("late_submission_count", "mean"),
        success_rate_pct=("is_successful", lambda s: s.mean() * 100),
        pass_pct=("final_result", lambda s: (s == "Pass").mean() * 100),
        distinction_pct=("final_result", lambda s: (s == "Distinction").mean() * 100),
        fail_pct=("is_fail", lambda s: s.mean() * 100),
        withdrawn_pct=("is_withdrawn", lambda s: s.mean() * 100),
    )

    persona_meta = assign_persona_metadata(raw_stats)
    out["persona_label"] = out["cluster_id"].map(lambda c: persona_meta[c]["persona_label"])
    out["persona_short"] = out["cluster_id"].map(lambda c: persona_meta[c]["persona_short"])
    out["persona_risk_tier"] = out["cluster_id"].map(lambda c: persona_meta[c]["risk_tier"])

    dim_persona = raw_stats.reset_index()
    dim_persona["share_pct"] = dim_persona["total_enrollments"] / len(out) * 100
    dim_persona["persona_label"] = dim_persona["cluster_id"].map(lambda c: persona_meta[c]["persona_label"])
    dim_persona["persona_short"] = dim_persona["cluster_id"].map(lambda c: persona_meta[c]["persona_short"])
    dim_persona["risk_tier"] = dim_persona["cluster_id"].map(lambda c: persona_meta[c]["risk_tier"])
    dim_persona["color_hex"] = dim_persona["cluster_id"].map(lambda c: persona_meta[c]["color_hex"])
    dim_persona["description"] = dim_persona["cluster_id"].map(lambda c: persona_meta[c]["description"])
    dim_persona["recommended_action"] = dim_persona["cluster_id"].map(lambda c: persona_meta[c]["recommended_action"])

    dim_persona = dim_persona.sort_values("success_rate_pct", ascending=False).reset_index(drop=True)
    return out, dim_persona, eval_df, pca.explained_variance_ratio_


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    """Mendeteksi anomali statistik (IsolationForest) sekaligus menandai kasus paradoks retensi."""
    out = df.copy()
    scaler = StandardScaler()
    X_anom = scaler.fit_transform(out[ANOMALY_FEATURE_COLS].to_numpy())

    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=1,
    )
    preds = iso.fit_predict(X_anom)
    # Semakin besar anomaly_score, semakin tidak biasa (negate decision_function)
    raw_score = -iso.decision_function(X_anom)

    out["is_statistical_anomaly"] = (preds == -1).astype(int)
    out["anomaly_score"] = np.round(raw_score, 4)

    # Ambang kuantil berbasis data untuk kasus paradoks yang bermakna bagi dosen/kaprodi
    q75_days = out.loc[out["has_vle_activity"] == 1, "active_days"].quantile(0.75)
    q75_clicks = out.loc[out["has_vle_activity"] == 1, "total_clicks"].quantile(0.75)
    q75_score = out["avg_assessment_score"].dropna().quantile(0.75)
    q95_late = out.loc[out["has_scored_assessment"] == 1, "late_submission_count"].quantile(0.95)

    cond_active_fail = (
        (out["final_result"] == "Fail")
        & (out["active_days"] >= q75_days)
        & (out["total_clicks"] >= q75_clicks)
    )
    cond_high_score_withdrawn = (
        (out["final_result"] == "Withdrawn")
        & (out["avg_assessment_score"] >= q75_score)
        & (out["scored_assessment_count"] >= 2)
    )
    cond_extreme_late = (
        (out["late_submission_count"] >= q95_late)
        & (out["is_at_risk"] == 1)
    )

    out["anomaly_type"] = np.select(
        [
            cond_high_score_withdrawn,
            cond_active_fail,
            cond_extreme_late,
            out["is_statistical_anomaly"] == 1,
        ],
        [
            "Nilai Tinggi tapi Withdrawn",
            "Aktif Tinggi tapi Fail",
            "Terlambat Ekstrem & Berisiko",
            "Anomali Pola Belajar",
        ],
        default="Normal",
    )
    out["anomaly_priority_flag"] = (out["anomaly_type"] != "Normal").astype(int)
    return out


def build_summary_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Membuat tabel ringkasan agregat siap konsumsi Power BI / Looker Studio."""
    # 1. Ringkasan per module-presentation
    mod_pres = (
        df.groupby(["module_presentation_key", "code_module", "code_presentation", "semester_type", "cohort_year", "module_presentation_length"])
        .agg(
            total_enrollments=("student_key", "size"),
            unique_students=("id_student", "nunique"),
            pass_count=("final_result", lambda s: (s == "Pass").sum()),
            distinction_count=("final_result", lambda s: (s == "Distinction").sum()),
            fail_count=("is_fail", "sum"),
            withdrawn_count=("is_withdrawn", "sum"),
            success_rate_pct=("is_successful", lambda s: s.mean() * 100),
            fail_rate_pct=("is_fail", lambda s: s.mean() * 100),
            withdrawn_rate_pct=("is_withdrawn", lambda s: s.mean() * 100),
            at_risk_rate_pct=("is_at_risk", lambda s: s.mean() * 100),
            median_clicks=("total_clicks", "median"),
            median_active_days=("active_days", "median"),
            mean_submission_rate=("submission_rate", "mean"),
            mean_assessment_score=("avg_assessment_score", "mean"),
            mean_late_count=("late_submission_count", "mean"),
            anomaly_count=("anomaly_priority_flag", "sum"),
            paradox_case_count=("anomaly_type", lambda s: s.isin(["Nilai Tinggi tapi Withdrawn", "Aktif Tinggi tapi Fail"]).sum()),
        )
        .reset_index()
        .sort_values("at_risk_rate_pct", ascending=False)
    )

    # 2. Ringkasan retensi per dimensi demografi (long format agar fleksibel di Power BI)
    demo_cols = [
        ("highest_education", "Pendidikan Tertinggi"),
        ("imd_band_clean", "Indeks Deprivation (IMD)"),
        ("age_band", "Kelompok Usia"),
        ("gender", "Jenis Kelamin"),
        ("disability", "Disabilitas"),
        ("region", "Region"),
    ]
    demo_frames = []
    for col, label in demo_cols:
        grp = (
            df.groupby(col)
            .agg(
                total_enrollments=("student_key", "size"),
                success_rate_pct=("is_successful", lambda s: s.mean() * 100),
                fail_rate_pct=("is_fail", lambda s: s.mean() * 100),
                withdrawn_rate_pct=("is_withdrawn", lambda s: s.mean() * 100),
                at_risk_rate_pct=("is_at_risk", lambda s: s.mean() * 100),
                median_clicks=("total_clicks", "median"),
                mean_assessment_score=("avg_assessment_score", "mean"),
            )
            .reset_index()
            .rename(columns={col: "category"})
        )
        grp.insert(0, "dimension", label)
        grp.insert(1, "dimension_col", col)
        demo_frames.append(grp)
    demo_summary = pd.concat(demo_frames, ignore_index=True)

    # 3. Daftar prioritas anomali untuk tindak lanjut dosen/penasihat akademik
    anomalies_list = (
        df.loc[df["anomaly_priority_flag"] == 1, [
            "id_student",
            "code_module",
            "code_presentation",
            "final_result",
            "persona_label",
            "anomaly_type",
            "anomaly_score",
            "is_statistical_anomaly",
            "total_clicks",
            "active_days",
            "active_vle_sites",
            "submission_rate",
            "scored_assessment_count",
            "assessment_count",
            "avg_assessment_score",
            "late_submission_count",
            "studied_credits",
            "num_prev_attempts",
            "highest_education",
            "imd_band_clean",
            "age_band",
            "disability",
        ]]
        .sort_values(
            by=["anomaly_type", "anomaly_score"],
            ascending=[True, False],
        )
        .reset_index(drop=True)
    )

    return mod_pres, demo_summary, anomalies_list


def run_pipeline(base_dir: Path = BASE_DIR, output_dir: Path = OUTPUT_DIR) -> dict[str, object]:
    """Menjalankan seluruh pipeline end-to-end dan mengekspor CSV ke `output_bi/`."""
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_and_integrate_star_schema(base_dir)
    featured_df = engineer_behavior_features(raw_df)
    clustered_df, dim_persona, eval_df, pca_var_ratio = run_clustering(featured_df, n_clusters=5)
    enriched_df = detect_anomalies(clustered_df, contamination=0.05)
    mod_summary, demo_summary, anomalies_list = build_summary_tables(enriched_df)

    # Export CSV siap Power BI / Looker Studio (UTF-8 BOM agar Excel Windows juga rapi)
    fact_export_cols = [
        "student_key",
        "id_student",
        "module_presentation_key",
        "code_module",
        "code_presentation",
        "semester_type",
        "cohort_year",
        "module_presentation_length",
        "outcome_key",
        "final_result",
        "outcome_category",
        "is_successful",
        "is_fail",
        "is_withdrawn",
        "is_at_risk",
        "gender",
        "region",
        "highest_education",
        "imd_band_clean",
        "age_band",
        "disability",
        "num_prev_attempts",
        "studied_credits",
        "total_clicks",
        "active_days",
        "active_vle_sites",
        "assessment_count",
        "scored_assessment_count",
        "avg_assessment_score",
        "late_submission_count",
        "has_vle_activity",
        "has_scored_assessment",
        "submission_rate",
        "clicks_per_day",
        "clicks_per_site",
        "late_rate",
        "cluster_id",
        "persona_label",
        "persona_short",
        "persona_risk_tier",
        "pca_1",
        "pca_2",
        "is_statistical_anomaly",
        "anomaly_score",
        "anomaly_type",
        "anomaly_priority_flag",
    ]
    enriched_df[fact_export_cols].round(4).to_csv(
        output_dir / "fact_student_retention_enriched.csv", index=False, encoding="utf-8-sig"
    )
    dim_persona.round(2).to_csv(output_dir / "dim_persona.csv", index=False, encoding="utf-8-sig")
    eval_df.round(4).to_csv(output_dir / "clustering_evaluation.csv", index=False, encoding="utf-8-sig")
    mod_summary.round(2).to_csv(output_dir / "summary_module_retention.csv", index=False, encoding="utf-8-sig")
    demo_summary.round(2).to_csv(output_dir / "summary_demographics_retention.csv", index=False, encoding="utf-8-sig")
    anomalies_list.round(4).to_csv(output_dir / "anomalies_action_list.csv", index=False, encoding="utf-8-sig")

    return {
        "enriched_df": enriched_df,
        "dim_persona": dim_persona,
        "eval_df": eval_df,
        "mod_summary": mod_summary,
        "demo_summary": demo_summary,
        "anomalies_list": anomalies_list,
        "pca_var_ratio": pca_var_ratio,
        "output_dir": output_dir,
    }


if __name__ == "__main__":
    results = run_pipeline()
    enriched = results["enriched_df"]
    dim_persona = results["dim_persona"]
    anomalies = results["anomalies_list"]
    pca_var = results["pca_var_ratio"]

    print(f"Pipeline selesai! Output disimpan di: {results['output_dir']}")
    print(f"Total baris enriched: {len(enriched):,}")
    print(f"PCA explained variance (2 komponen): {pca_var.sum() * 100:.2f}% ({pca_var[0]*100:.2f}%, {pca_var[1]*100:.2f}%)")
    print("\nRingkasan Persona (K-Means k=5):")
    print(
        dim_persona[[
            "cluster_id", "persona_label", "risk_tier", "total_enrollments",
            "share_pct", "median_clicks", "median_active_days",
            "mean_submission_rate", "mean_score_filled", "mean_late_rate",
            "success_rate_pct", "fail_pct", "withdrawn_pct",
        ]].round(2).to_string(index=False)
    )
    print("\nDistribusi anomaly_type:")
    print(enriched["anomaly_type"].value_counts().to_string())
    print(f"\nTotal kasus prioritas anomali: {len(anomalies):,}")

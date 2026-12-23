# Student Retention & Learning Behavior Analytics (OULAD Star Schema)

Project **DWBI & Data Mining** untuk menganalisis retensi akademik, membentuk **persona perilaku belajar** menggunakan *K-Means Clustering*, mendeteksi **kasus anomali/paradoks** menggunakan *IsolationForest* + aturan berbasis domain, serta menyediakan output siap pakai untuk **Streamlit**, **Power BI**, maupun **Looker Studio**.

> File `Dataset_OULAD.zip` dan `star-schema.jpeg` tetap dibiarkan utuh. Notebook `prediksi_hasil_akademik.ipynb` tetap mempertahankan seluruh sel lama (Bagian 1–9) dan kini juga dilengkapi Bagian 10 (*Prediksi berbasis parameter / Simulasi What-If*).

## Struktur Project

```text
data-mining-dwbi/
├── Dataset_OULAD.zip                  # Data sumber star schema (4 tabel)
├── star-schema.jpeg                   # Diagram star schema
├── prediksi_hasil_akademik.ipynb      # Notebook klasifikasi awal (tidak diubah)
├── retention_analytics_pipeline.py    # Pipeline ETL + Clustering + Anomaly + Ekspor CSV BI
├── student_retention_analytics.ipynb  # Notebook analisis lengkap (sudah dieksekusi + grafik)
├── app_dashboard.py                   # Dashboard BI interaktif (Streamlit + Plotly)
├── requirements.txt                   # Daftar dependensi Python
└── output_bi/                         # Tabel analitik siap impor Power BI / Looker Studio
    ├── fact_student_retention_enriched.csv
    ├── dim_persona.csv
    ├── clustering_evaluation.csv
    ├── summary_module_retention.csv
    ├── summary_demographics_retention.csv
    └── anomalies_action_list.csv
```

## Cara Menjalankan

### 1. Instal dependensi dashboard (sekali saja)
Paket `pandas`, `numpy`, `scikit-learn`, `matplotlib`, dan `seaborn` sudah umum tersedia. Untuk menjalankan dashboard interaktif, instal `streamlit` dan `plotly`:

```powershell
pip install -r requirements.txt
```

### 2. Jalankan ulang pipeline analitik (jika data diperbarui)
```powershell
python retention_analytics_pipeline.py
```

### 3. Buka notebook analisis lengkap
Buka `student_retention_analytics.ipynb` di VS Code / Jupyter Notebook.

### 4. Jalankan dashboard BI interaktif (Streamlit)
```powershell
streamlit run app_dashboard.py
```

## Panduan Impor ke Power BI / Looker Studio

1. Impor `output_bi/fact_student_retention_enriched.csv` sebagai **tabel fakta utama** (32.593 baris).
2. Impor `output_bi/dim_persona.csv` sebagai **tabel dimensi persona** (5 baris).
3. Buat relasi **1-to-Many**: `dim_persona[cluster_id]` → `fact_student_retention_enriched[cluster_id]`.
4. Tabel ringkasan `summary_module_retention.csv`, `summary_demographics_retention.csv`, dan `anomalies_action_list.csv` juga tersedia untuk widget tabel/visual cepat.

## Catatan Metodologi

Fitur VLE dan assessment merupakan **agregat satu periode penuh**. Project ini dirancang untuk **evaluasi retrospektif, segmentasi persona, dan peninjauan prioritas intervensi**, bukan klaim prediksi dini per minggu atau hubungan sebab-akibat.

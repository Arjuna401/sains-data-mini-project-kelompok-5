# Draf Postingan LinkedIn (Tugas Mandiri M4 — Portofolio Industri)

> Gunakan bersama 3 gambar carousel 1:1 di folder `images/`:
> 1. `images/01-cover.webp`
> 2. `images/02-hasil-evaluasi-model.webp`
> 3. `images/03-insight-bisnis.webp`

---

## Versi 1 — Peran Project Lead (Arjuna Putra Raspati Pinayungan — `41525010139`)

Bagaimana model Machine Learning dengan akurasi **95,21%** bisa tetap kecolongan **49 dari 50 pasien berisiko stroke** hanya karena salah memilih metrik evaluasi?

Dalam mini project mata kuliah Sains Data di Universitas Mercu Buana, saya bersama tim **Kelompok 5** membangun sistem deteksi dini risiko stroke menggunakan **Stroke Prediction Dataset** (5.110 data pasien, hanya 4,87% kasus stroke — rasio ketidakseimbangan ~19,5:1).

**Apa yang kami kerjakan:**
- Melakukan EDA & *preprocessing pipeline* (imputasi median `bmi` tanpa *data leakage*) dengan *stratified split* 80:20 (1.022 data uji, 50 kasus stroke aktual).
- Membandingkan 8 konfigurasi **Logistic Regression** vs **Random Forest** (ditambah pembanding **Decision Tree**) dengan teknik penanganan *imbalanced data*: **Baseline**, **Class Weight**, **SMOTE**, dan **SMOTENC**.
- Menerjemahkan *Confusion Matrix* ke simulasi biaya risiko relatif (`FN:FP` 1:1 hingga 20:1), melakukan *error analysis* pada kasus *False Negative* (indeks 133), serta membangun dashboard interaktif menggunakan **Streamlit**.

**Hasil Utama pada 1.022 Data Uji (50 Kasus Stroke Aktual):**
- **LR - Baseline:** Accuracy 95,21%, tetapi **Recall hanya 2%** (49 pasien kecolongan / *False Negative*).
- **LR - SMOTENC:** **Recall melonjak ke 80%** (40 pasien terdeteksi, FN turun dari 49 menjadi 10 — turun ~79,6%!), **F1-Score tertinggi 0,2410**, dengan FP paling rendah di kelasnya (242).
- **LR - SMOTE:** **ROC-AUC tertinggi 0,8450** dengan Recall 80%.

**Pelajaran terbesar saya (peran: Project Lead — Arjuna Putra Raspati Pinayungan):**
Akurasi tinggi tidak ada artinya pada data yang sangat timpang. Mengubah pendekatan dari sekadar mengejar *Accuracy* menjadi menekan **False Negative** dan menghitung dampak biaya risiko menjadikan model jauh lebih relevan untuk kebutuhan skrining awal di dunia nyata *(catatan: proyek ini merupakan eksperimen akademik dan bukan alat diagnosis medis)*.

- **Kode, Notebook, Artikel Ilmiah & Dashboard GitHub:** https://github.com/Arjuna401/sains-data-mini-project-kelompok-5
- **Cara Menjalankan Dashboard Lokal:** `pip install -r dashboard/requirements.txt && streamlit run dashboard/app.py`

Terbuka untuk masukan dan diskusi dari rekan-rekan praktisi data!

#DataScience #MachineLearning #PortfolioProject #Python #ImbalancedData #StrokePrediction #UniversitasMercuBuana

---

## Versi 2 — Peran Machine Learning Modeler & Full-Stack Dashboard Developer (Bayu Samudra B — `41525010020`)

Bagaimana sebuah model Machine Learning dengan **Accuracy 95,21%** justru gagal mendeteksi **49 dari 50 pasien berisiko stroke**?

Di dunia nyata, data medis hampir selalu ekstrem tidak seimbang (*imbalanced data*). Pada Mini Project mata kuliah Sains Data di **Universitas Mercu Buana**, saya bersama **Kelompok 5** mengerjakan studi kasus deteksi dini risiko stroke menggunakan *Stroke Prediction Dataset* (5.110 pasien, hanya **4,87%** kasus stroke — rasio 19,5:1).

Sebagai **Machine Learning Modeler & pengembang dashboard web lokal**, berikut pendekatan teknis yang saya bangun:
- Merancang *preprocessing pipeline* anti-*data leakage* (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, dan `OrdinalEncoder` khusus SMOTENC) di dalam `imblearn.pipeline` pada *stratified split* 80:20 (1.022 data uji, 50 kasus stroke aktual).
- Membandingkan **Logistic Regression**, **Random Forest**, dan pembanding **Decision Tree** pada strategi **Baseline**, **Class Weight**, **SMOTE**, dan **SMOTENC**.
- Melakukan *Error Analysis* mendalam pada kasus *False Negative* atipikal (indeks 94, pasien usia 45 tahun tanpa komorbiditas tercatat) serta membangun **dashboard web lokal interaktif (Streamlit)** untuk simulasi *threshold*, analisis biaya risiko `FN:FP`, hingga demo prediksi pasien secara *real-time*.

**Angka Dampak Utama (1.022 Data Uji — 50 Kasus Stroke Aktual):**
- **LR - Baseline:** Accuracy 95,21%, tetapi **Recall hanya 2%** (49 pasien kecolongan / FN).
- **DT - Baseline (Pembanding):** Recall 18% (41 FN), namun ROC-AUC hanya 0,5648 akibat *overfitting* pohon tunggal.
- **LR - SMOTENC:** **Recall melonjak dari 2% ke 80%** (40 pasien terdeteksi; FN turun 79,6% dari 49 menjadi 10), meraih **F1-Score tertinggi 0,2410**, dengan FP paling rendah di kelasnya (242) dan biaya risiko terendah pada rasio `FN:FP` 10:1 hingga 20:1.
- **LR - SMOTE:** Mencatat **ROC-AUC tertinggi 0,8450** dengan Recall 80%.

Pelajaran terbesar saya sebagai ML Modeler: model terbaik bukanlah yang paling kompleks atau paling tinggi *Accuracy*-nya, melainkan yang mampu menekan kesalahan paling mahal secara bisnis dan transparan terhadap keterbatasannya *(proyek ini adalah eksperimen akademik, bukan alat diagnosis medis)*.

- **Repositori GitHub (Kode, Notebook, Dashboard Lokal & Laporan):** https://github.com/Arjuna401/sains-data-mini-project-kelompok-5
- **Google Colab Kelompok 5:** https://colab.research.google.com/drive/16uJXoVjCXrD39-8kt4rw2AEJ8s-AEKsj
- **Jalankan Dashboard Web Lokal:** `pip install -r dashboard/requirements.txt && streamlit run dashboard/app.py`

Terbuka untuk masukan, diskusi, dan kolaborasi dari rekan-rekan praktisi Data Science & ML!

#DataScience #MachineLearning #PortfolioProject #Python #ImbalancedData #StrokePrediction #Streamlit #UniversitasMercuBuana

---

## Versi 3 — Professional English (No Emoji — Bayu Samudra B)

How can a Machine Learning model with 95.21% accuracy still miss 49 out of 50 actual stroke patients?

In healthcare, real-world datasets are almost always severely imbalanced. As part of our Data Science mini project at Universitas Mercu Buana, my team (Group 5) built an end-to-end early stroke risk screening pipeline using the Stroke Prediction Dataset (5,110 patients, with only 4.87% positive stroke cases — a 19.5:1 imbalance ratio).

What we built (My role: Machine Learning Modeler & Full-Stack Dashboard Developer):
- Designed a leakage-free preprocessing pipeline (median imputation for BMI, StandardScaler, OneHotEncoder, and OrdinalEncoder specifically for SMOTENC) using an 80:20 stratified split (1,022 test patients, 50 actual stroke cases).
- Benchmarked Logistic Regression, Random Forest, and Decision Tree across four imbalanced-data strategies: Baseline, Class Weight, SMOTE, and SMOTENC, prioritizing the reduction of False Negatives.
- Translated the Confusion Matrix into an asymmetric cost-risk analysis (FN vs. FP), conducted individual Error Analysis on an atypical False Negative case (test index #94), and developed an interactive local Streamlit dashboard for real-time threshold tuning, risk-cost simulation, and patient risk screening.

Key Results on 1,022 Test Samples (50 Actual Stroke Cases):
- Logistic Regression (Baseline): 95.21% Accuracy, but only 2% Recall (49 missed stroke cases / False Negatives).
- Decision Tree (Baseline): 18% Recall (41 False Negatives), with 0.5648 ROC-AUC due to single-tree overfitting.
- Logistic Regression + SMOTENC: Recall improved from 2% to 80% (40 of 50 stroke cases detected — reducing False Negatives by 79.6%, from 49 down to 10), achieving the highest F1-Score (0.2410) and the lowest relative risk cost at 10:1 and 20:1 FN-to-FP cost ratios.
- Logistic Regression + SMOTE: Highest ROC-AUC at 0.8450 with 80% Recall.

Key takeaway: High accuracy is misleading on heavily imbalanced datasets. Shifting evaluation toward Recall, asymmetric error costs (FN vs. FP), and granular Error Analysis makes predictive models far more meaningful for early screening workflows. Note: this project is an academic experiment and is not intended as a clinical diagnostic tool.

Tech Stack: Python, Pandas, Scikit-Learn, Imbalanced-Learn (SMOTE/SMOTENC), Matplotlib, Seaborn, Streamlit.
GitHub Repository (Code, Notebook, Dashboard & Report): https://github.com/Arjuna401/sains-data-mini-project-kelompok-5

I welcome feedback, insights, and discussions from fellow Data Science and Machine Learning practitioners.

#DataScience #MachineLearning #PortfolioProject #Python #ImbalancedData #StrokePrediction #Streamlit #UniversitasMercuBuana

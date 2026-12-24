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
- **Jalankan Dashboard Web Lokal:** `pip install -r dashboard/requirements.txt && streamlit run dashboard/app.py`

Terbuka untuk masukan, diskusi, dan kolaborasi dari rekan-rekan praktisi Data Science & ML!

#DataScience #MachineLearning #PortfolioProject #Python #ImbalancedData #StrokePrediction #Streamlit #UniversitasMercuBuana

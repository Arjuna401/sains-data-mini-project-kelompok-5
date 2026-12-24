# Lembar Kerja Tugas Mandiri Individu — Pertemuan 15

**Mata Kuliah:** Sains Data (Kode: W152500014)  
**Program Studi / Fakultas:** Teknik Informatika / Fakultas Ilmu Komputer — Universitas Mercu Buana  
**Dosen Pengampu:** Sukma Wardhana, S.Kom., M.Kom.  
**Kelompok:** Kelompok 5 — Deteksi Dini Risiko Stroke Menggunakan Machine Learning (*Imbalanced Data*)

---

## Identitas Individu

| Komponen | Isian |
| :--- | :--- |
| **Nama Lengkap** | Arjuna Putra Raspati Pinayungan |
| **NIM** | 41525010139 |
| **Peran** | Project Lead & Data Governance |
| **Tautan Google Colab Pribadi (Restart & Run All)** | https://colab.research.google.com/drive/1ZfFVbrB8do0kKQSr3reJQqMgTuOgNbYG?usp=sharing |
| **Tautan Branch Kerja GitHub** | https://github.com/Arjuna401/sains-data-mini-project-kelompok-5/tree/punyaarjuna |
| **Tautan Repositori Kelompok 5** | https://github.com/Arjuna401/sains-data-mini-project-kelompok-5 |

---

## M1. Audit & Reproduksi Kode (Sub-CPMK 31.1 & 43.1)

**Bukti Hasil Restart & Run All di Google Colab Pribadi (Tabel Perbandingan Final 8 Model):**

![Bukti Restart & Run All Colab Pribadi](../images/m1-colab-arjuna.png)

**Ringkasan Hasil Evaluasi & Simulasi Biaya Risiko pada 1.022 Data Uji (50 Kasus Stroke Aktual):**

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TN | FP | FN | TP | Biaya (FN:FP = 10:1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LR - Baseline | 0,9521 | 1,0000 | 0,0200 | 0,0392 | 0,8417 | 972 | 0 | 49 | 1 | 490 |
| LR - Class Weight | 0,7456 | 0,1379 | 0,8000 | 0,2353 | 0,8437 | 722 | 250 | 10 | 40 | 350 |
| LR - SMOTE | 0,7515 | 0,1408 | 0,8000 | 0,2395 | **0,8450** | 728 | 244 | 10 | 40 | 344 |
| RF - Baseline | 0,9481 | 0,2857 | 0,0400 | 0,0702 | 0,7862 | 967 | 5 | 48 | 2 | 485 |
| RF - Class Weight | 0,9501 | 0,0000 | 0,0000 | 0,0000 | 0,7614 | 971 | 1 | 50 | 0 | 501 |
| RF - SMOTE | 0,9207 | 0,1220 | 0,1000 | 0,1099 | 0,7432 | 936 | 36 | 45 | 5 | 486 |
| **LR - SMOTENC** | 0,7534 | 0,1418 | **0,8000** | **0,2410** | 0,8373 | 730 | 242 | **10** | **40** | **342** |
| RF - SMOTENC | 0,8943 | 0,1778 | 0,3200 | 0,2286 | 0,7828 | 898 | 74 | 34 | 16 | 414 |

**Penjelasan Bisnis:**  
Berdasarkan reproduksi kode di Google Colab pribadi, model kandidat utama **LR - SMOTENC** menghasilkan **Recall 0,80 (80%)** dengan **TP = 40**, **FN = 10**, **FP = 242**, dan **TN = 730** dari `1.022` data uji (`50` pasien stroke aktual). Dalam perspektif tata kelola risiko layanan kesehatan, angka `TP = 40` berarti sistem skrining awal berhasil menjaring 80% pasien berisiko stroke untuk segera dirujuk ke pemeriksaan lanjutan. Jumlah pasien kecolongan (`FN = 10`) turun **79,6%** dibandingkan `LR - Baseline` (Accuracy `95,21%` namun Recall hanya `2%` dengan `FN = 49`). Ketika diterjemahkan ke simulasi biaya risiko dengan rasio `FN:FP = 10:1`, `LR - SMOTENC` mencatat total biaya relatif terendah (**342 unit**) dibandingkan `LR - Baseline` (`490` unit) maupun `RF - SMOTENC` (`414` unit). Konsekuensinya adalah `242` *False Positive* yang membutuhkan pemeriksaan verifikasi dokter, sehingga model ini berfungsi murni sebagai alat bantu penyaringan awal (*triage*) dan bukan diagnosis medis.

---

## M2. Analisis Kritis & 1 Kasus Kegagalan Model (Sub-CPMK 41.1 & 62.1)

| Atribut Kasus | Nilai Detail |
| :--- | :--- |
| **Model & Indeks Data Uji** | Logistic Regression + SMOTE \| Baris Uji Indeks `133` |
| **Status Prediksi & Probabilitas** | Aktual: `1` (Stroke) \| Prediksi: `0` (Tidak Stroke) \| Probabilitas Stroke: `0,1364` \| **False Negative (FN)** |
| **Profil Lengkap Pasien** | `Female`, Usia `38` thn, Hipertensi: `0`, Penyakit Jantung: `0`, Menikah: `Yes`, Kerja: `Private`, Wilayah: `Rural`, Glukosa: `101,45` mg/dL, BMI: Kosong (diimputasi median), Merokok: `formerly smoked` |

**Dugaan Penyebab Teknis:**  
Kesalahan *False Negative* pada baris uji indeks `133` (probabilitas stroke hanya `0,1364`, jauh di bawah ambang `0,50`) disebabkan oleh kombinasi keterbatasan fitur, sifat linier model, dan imputasi nilai hilang. Secara statistik pada dataset, kasus stroke sangat didominasi oleh pasien usia lanjut serta penderita hipertensi, penyakit jantung, atau kadar glukosa tinggi. Sebaliknya, pasien indeks `133` berusia relatif muda (`38` tahun), tidak memiliki hipertensi maupun penyakit jantung, dan kadar glukosanya normal-batas (`101,45` mg/dL). Selain itu, nilai `bmi` pasien yang kosong diimputasi menggunakan median populasi keseluruhan sehingga menghilangkan potensi sinyal risiko obesitas individual. Karena Logistic Regression memodelkan hubungan aditif linier berbobot koefisien, bobot negatif dari usia muda dan ketiadaan komorbiditas menekan skor *log-odds* ke kelas negatif. Walaupun SMOTE mensintesis sampel minoritas baru pada ruang fitur latih, sampel sintetis lebih banyak terbentuk di klaster pasien berisiko tinggi konvensional sehingga kasus minoritas muda berprofil atipikal tetap sulit dipisahkan.

**1 Usulan Perbaikan Konkret:**  
Menambahkan fitur indikator *missingness* untuk BMI (`bmi_is_missing`) serta melakukan *cost-sensitive threshold tuning* berbasis validasi silang (*Stratified 5-Fold Cross-Validation* pada data latih, bukan data uji) untuk menguji ambang batas yang lebih rendah (misalnya `0,20–0,35`) sesuai rasio biaya `FN:FP`, atau membandingkan model non-linier berpenalti seperti XGBoost/LightGBM dengan kalibrasi probabilitas.

---

## M3. Log Kontribusi & Refleksi Mandiri (200–300 Kata) (Sub-CPMK 71.1 & 72.1)

Kontribusi murni saya dalam Mini Project Kelompok 5 berfokus pada peran Project Lead dan Data Governance, meliputi pengelolaan repositori GitHub publik (`https://github.com/Arjuna401/sains-data-mini-project-kelompok-5`), koordinasi pembagian peran lima anggota, penyusunan kamus data pada [`data/DATA_DICTIONARY.md`](../data/DATA_DICTIONARY.md), serta audit reproduktibilitas pada [`notebook/FINAL_MINI_PROJECT_KELOMPOK_5_STROKE_PREDICTION.ipynb`](../notebook/FINAL_MINI_PROJECT_KELOMPOK_5_STROKE_PREDICTION.ipynb). Saya juga menambahkan modul simulasi analisis biaya risiko (`FN` vs `FP`) pada [`dashboard/app.py`](../dashboard/app.py), menyusun laporan artikel ilmiah 11 halaman di folder `report/`, pitch deck 10 slide di folder `slides/`, serta merapikan [`README.md`](../README.md) sesuai standar portofolio.

Kendala tersulit yang saya hadapi adalah memperbaiki struktur eksekusi notebook setelah penambahan eksperimen SMOTENC dan memastikan notebook dapat berjalan ulang dari awal hingga akhir (*Restart & Run All*) di luar lingkungan Google Colab. Pada versi awal, terdapat sel duplikat pada definisi `preprocessor_smote` yang menyebabkan `NameError` saat urutan sel diubah, serta penggunaan *path hardcode* `/content/` yang langsung gagal ketika dijalankan di lingkungan lokal. Saya mengatasinya dengan menghapus sel duplikat, mengimpor `OrdinalEncoder` langsung pada blok SMOTENC, serta menambahkan pencarian *path* portabel untuk Google Colab maupun folder lokal.

Pelajaran utama yang saya peroleh dari *Data Science Lifecycle* adalah tata kelola data dan keselarasan metrik bisnis sama pentingnya dengan pemilihan algoritma. Pada data tidak seimbang (`4,87%` stroke), akurasi `95,21%` menyesatkan karena mengabaikan 49 dari 50 pasien berisiko. Setiap tahap—dari validasi kualitas data, pencegahan *data leakage*, hingga penerjemahan *Confusion Matrix* menjadi dampak biaya risiko—menentukan apakah solusi benar-benar layak sebagai alat bantu skrining akademik.

---

## M4. Draf Postingan LinkedIn — Versi Peran Project Lead (Nilai Tambah Portofolio)

> Bagaimana model Machine Learning dengan Accuracy **95,21%** bisa kecolongan **49 dari 50 pasien berisiko stroke** hanya karena salah memilih metrik evaluasi?
>
> Dalam Mini Project Sains Data (Universitas Mercu Buana), saya memimpin tim **Kelompok 5** membangun sistem deteksi dini risiko stroke menggunakan **Stroke Prediction Dataset** (`5.110` pasien, hanya `4,87%` kasus stroke — rasio `19,5:1`).
>
> **Pendekatan & Tata Kelola Proyek yang Kami Bangun:**
> - Menyusun kamus data & *preprocessing pipeline* anti-*data leakage* (*stratified split* 80:20 pada `1.022` data uji).
> - Membandingkan 8 konfigurasi Logistic Regression & Random Forest (Baseline, Class Weight, SMOTE, SMOTENC).
> - Menerjemahkan *Confusion Matrix* ke simulasi biaya risiko `FN:FP` (`1:1` hingga `20:1`), *Error Analysis*, & Dashboard Streamlit.
>
> **Angka Dampak Utama (`1.022` Data Uji — `50` Kasus Stroke):**
> - **LR - Baseline:** Accuracy `95,21%` | Recall hanya `2%` (`49` pasien kecolongan).
> - **LR - SMOTENC:** Recall melonjak ke `80%` (`40` terdeteksi; `FN` turun `79,6%` ke `10`), F1-Score tertinggi `0,2410`, dan total biaya risiko terendah (`342` unit pada rasio `FN:FP = 10:1`).
> - **LR - SMOTE:** ROC-AUC tertinggi `0,8450` dengan Recall `80%`.
>
> **Refleksi Project Lead:** Akurasi tinggi tidak ada artinya jika melanggar prosedur evaluasi atau gagal menekan risiko bisnis/keselamatan yang paling mahal *(eksperimen akademik, bukan alat diagnosis medis)*.
>
> Repositori GitHub: https://github.com/Arjuna401/sains-data-mini-project-kelompok-5  
> Dashboard Lokal: `pip install -r dashboard/requirements.txt && streamlit run dashboard/app.py`
>
> #DataScience #MachineLearning #PortfolioProject #Python #ImbalancedData #StrokePrediction #UniversitasMercuBuana

# Deteksi Dini Risiko Stroke Menggunakan Machine Learning (Imbalanced Data)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Imbalanced-Learn](https://img.shields.io/badge/Imbalanced--Learn-SMOTE%20%7C%20SMOTENC-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Localhost%20Dashboard-red)

**Mini Project Sains Data (W152500014) – Pertemuan 15**  
**Kelompok 5 – Teknik Informatika, Fakultas Ilmu Komputer, Universitas Mercu Buana**  
**Dosen Pengampu:** Sukma Wardhana, S.Kom., M.Kom.

---

## 1. Business Problem

Pada dataset kesehatan berskala populasi, kasus positif stroke merupakan kelas minoritas yang sangat kecil dibandingkan kasus tidak stroke (**4,87%** vs **95,13%**, rasio ~19,5:1). Model klasifikasi konvensional yang hanya mengejar **Accuracy** berisiko mengabaikan pasien berisiko tinggi sehingga menghasilkan banyak **False Negative** (*kecolongan*).

Proyek ini membangun alur kerja *end-to-end* untuk membandingkan strategi penanganan *imbalanced data* (**Baseline**, **Class Weight**, **SMOTE**, dan **SMOTENC**) pada **Logistic Regression**, **Random Forest**, serta pembanding **Decision Tree**, menerjemahkan *Confusion Matrix* ke dalam simulasi analisis biaya risiko relatif (**FN vs FP**), membedah kasus kegagalan model (*Error Analysis*), dan menyajikan seluruh hasil dalam **Dashboard Web Lokal Interaktif (Streamlit)**.

---

## 2. Dataset & Kamus Data

Dataset yang digunakan adalah **Stroke Prediction Dataset** (Kaggle) pada berkas [`data/healthcare-dataset-stroke-data.csv`](data/healthcare-dataset-stroke-data.csv):

- **Ukuran:** 5.110 baris × 12 kolom (10 fitur prediktor setelah kolom `id` dihapus, 1 target biner `stroke`)
- **Distribusi Target:** `0` (Tidak Stroke) = 4.861 (95,13%) | `1` (Stroke) = 249 (4,87%) — rasio ~19,5:1
- **Kualitas Data:** 0 baris duplikat; 201 *missing values* pada kolom `bmi` (diimputasi dengan median di dalam *pipeline* latih untuk mencegah *data leakage*)
- **Kamus Data Lengkap:** lihat [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md)

---

## 3. Key Results

Evaluasi dilakukan pada **1.022 data uji** (20% *stratified split*, `random_state=42`; **50 kasus stroke aktual**):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | FN (Kecolongan) | FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LR - Baseline | 0,9521 | 1,0000 | 0,0200 | 0,0392 | 0,8417 | 49 | 0 |
| LR - Class Weight | 0,7456 | 0,1379 | 0,8000 | 0,2353 | 0,8437 | 10 | 250 |
| LR - SMOTE | 0,7515 | 0,1408 | 0,8000 | 0,2395 | **0,8450** | 10 | 244 |
| RF - Baseline | 0,9481 | 0,2857 | 0,0400 | 0,0702 | 0,7862 | 48 | 5 |
| RF - Class Weight | 0,9501 | 0,0000 | 0,0000 | 0,0000 | 0,7614 | 50 | 1 |
| RF - SMOTE | 0,9207 | 0,1220 | 0,1000 | 0,1099 | 0,7432 | 45 | 36 |
| **LR - SMOTENC** | 0,7534 | 0,1418 | **0,8000** | **0,2410** | 0,8373 | **10** | 242 |
| RF - SMOTENC | 0,8943 | 0,1778 | 0,3200 | 0,2286 | 0,7828 | 34 | 74 |
| DT - Baseline *(Pembanding)* | 0,9119 | 0,1552 | 0,1800 | 0,1667 | 0,5648 | 41 | 49 |
| DT - Class Weight *(Pembanding)* | 0,9295 | 0,1562 | 0,1000 | 0,1220 | 0,5361 | 45 | 27 |

**Temuan Utama:**
1. **Jebakan Accuracy:** `LR - Baseline` mencapai Accuracy 95,21%, tetapi Recall hanya 2% (49 dari 50 pasien stroke gagal terdeteksi).
2. **Dampak Penanganan Imbalance:** `LR - SMOTENC` dan `LR - SMOTE` meningkatkan Recall dari **0,02 menjadi 0,80** (mendeteksi 40 dari 50 kasus stroke; FN turun **79,6%** dari 49 menjadi 10).
3. **Pembanding Decision Tree:** `DT - Baseline` menangkap 9 kasus stroke (Recall 0,18) namun ROC-AUC hanya 0,5648 karena *overfitting* pohon tunggal, menegaskan keunggulan `Logistic Regression` terregularisasi dengan `SMOTENC`/`SMOTE`.
4. **Trade-off & Risiko Biaya:** `LR - SMOTENC` unggul pada F1-Score (`0,2410`) dan FP terendah di kelasnya (`242`), menghasilkan total biaya risiko relatif terendah pada rasio `FN:FP = 10:1` (342 unit) dan `20:1` (442 unit).

### Ringkasan Error Analysis (M2)

| Analis | Model | Indeks Uji | Jenis Error | Probabilitas Stroke | Ringkasan Profil Pasien |
|---|---|---:|---|---:|---|
| Arjuna Putra R. P. (`41525010139`) | `LR - SMOTE` | `#133` | False Negative | `0,1364` | Female, 38 thn, tanpa hipertensi/jantung, glukosa `101,45`, BMI kosong (imputasi median), `formerly smoked` |
| Bayu Samudra B (`41525010020`) | `LR - SMOTENC` *(dan `RF - SMOTENC`)* | `#94` (`ID 54385`) | False Negative | `0,1857` (`0,0550`) | Male, 45 thn, tanpa hipertensi/jantung, glukosa `64,14`, BMI `29,4` (lengkap), `never smoked` |

---

## 4. Repository Structure

```text
sains-data-mini-project-kelompok-5/
├── data/
│   ├── healthcare-dataset-stroke-data.csv                      # Dataset Stroke Prediction (5.110 baris)
│   └── DATA_DICTIONARY.md                                      # Kamus data lengkap 12 kolom
├── notebook/
│   └── FINAL_MINI_PROJECT_KELOMPOK_5_STROKE_PREDICTION.ipynb   # Notebook end-to-end (42 sel, Restart & Run All tested)
├── dashboard/
│   ├── app.py                                                  # Aplikasi Web Lokal Streamlit Interaktif (7 modul + live demo)
│   ├── requirements.txt                                        # Dependensi dashboard & ML lokal
│   └── *.csv                                                   # Tabel metrik, ROC, confusion matrix, threshold
├── report/
│   ├── Artikel_Ilmiah_Kelompok_5_Stroke_Prediction.pdf         # Laporan artikel ilmiah (11 halaman, sitasi APA)
│   ├── Artikel_Ilmiah_Kelompok_5_Stroke_Prediction.docx        # Sumber Word artikel ilmiah
│   ├── Lembar_Kerja_Mini_Project_Sains_Data_Kelompok_5.pdf     # Lembar Kerja Kelompok Pertemuan 15
│   ├── Lembar_Kerja_Mini_Project_Sains_Data_Kelompok_5.docx    # Sumber Word Lembar Kerja Kelompok
│   ├── LK_Individu_Arjuna_41525010139.md / .pdf                # Tugas Mandiri Individu — Arjuna Putra R. P.
│   ├── LK_Individu_Bayu_41525010020.md / .docx                 # Tugas Mandiri Individu — Bayu Samudra B
│   └── DRAFT_POSTINGAN_LINKEDIN_M4.md                          # Draf Portofolio LinkedIn (Versi Arjuna & Bayu)
├── slides/
│   ├── Pitch_Deck_Kelompok_5_Stroke_Prediction.pdf             # Slide presentasi (10 slide)
│   └── Pitch_Deck_Kelompok_5_Stroke_Prediction.pptx            # Sumber PowerPoint pitch deck
├── images/
│   ├── 01-cover.webp                                           # Visual carousel 1: Sampul
│   ├── 02-hasil-evaluasi-model.webp                            # Visual carousel 2: Hasil evaluasi model
│   ├── 03-insight-bisnis.webp                                  # Visual carousel 3: 3 insight & rekomendasi
│   ├── m1-colab-arjuna.png                                     # Bukti M1 Run All Colab (Arjuna)
│   └── m1_bayu_confusion_matrix_eval.png                       # Visual evaluasi M1 Confusion Matrix & Recall (Bayu)
├── .vscode/
│   └── tasks.json                                              # Shortcut launch Streamlit di VS Code (Ctrl+Shift+B)
├── requirements.txt                                            # Dependensi utama Streamlit + ML lokal
├── run_dashboard.bat                                           # Launcher 1-klik Dashboard Streamlit (Windows)
└── README.md
```

---

## 5. How to Run (Website Localhost via Streamlit di VS Code)

### Opsi 1 — Shortcut Langsung di VS Code
Buka folder repositori ini di **VS Code**, lalu tekan **`Ctrl + Shift + B`** untuk menjalankan task otomatis Streamlit. Website otomatis terbuka di **`http://localhost:8501`**.

### Opsi 2 — Terminal VS Code
```powershell
# Jika menggunakan .venv yang sudah disiapkan:
.\.venv\Scripts\streamlit.exe run dashboard\app.py

# Atau di komputer baru (install dependensi terlebih dahulu):
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

### Opsi 3 — Google Colab (Reproduksi Notebook)
- **Colab Arjuna (`41525010139`):** https://colab.research.google.com/drive/1ZfFVbrB8do0kKQSr3reJQqMgTuOgNbYG?usp=sharing
- **Colab Bayu (`41525010020`):** https://colab.research.google.com/drive/1DUuWj5AbyjOKtrfBUaI-p661n5tAQ1aA

---

## 6. Contributors & Roles (Kelompok 5)

| No | Nama & NIM | Peran | Tanggung Jawab Utama |
|---:|---|---|---|
| 1 | **Arjuna Putra Raspati Pinayungan** (`41525010139`) | Project Lead & Data Governance | Koordinasi proyek, perumusan masalah, integrasi hasil, manajemen GitHub, & tata kelola pengerjaan |
| 2 | **Bayu Samudra B** (`41525010020`) | Machine Learning Modeler & Full-Stack Dashboard Developer | Pembangunan, pelatihan, & evaluasi Logistic Regression, Decision Tree, dan Random Forest (Class Weight, SMOTE, SMOTENC), Error Analysis M2, serta pengembangan dashboard web lokal Streamlit |
| 3 | **Valiant Tegar Pratomo** (`41525010168`) | Data Analyst (EDA & Statistik) | Eksplorasi data (EDA), statistik deskriptif, analisis distribusi kelas, & interpretasi temuan EDA |
| 4 | **Pandu Pratama** (`41525010045`) | Data Engineer & Preprocessing | Pemeriksaan kualitas data, imputasi missing value, encoding, scaling, & pembagian data |
| 5 | **Muhammad Hafiz Azvi** (`41525010108`) | Scientific Writer & Revisi Laporan | Penyusunan & revisi laporan artikel ilmiah, ringkasan rekomendasi bisnis, & materi presentasi |

---

## 7. Disclaimer

Seluruh hasil pemodelan dan dashboard dalam repositori ini merupakan **eksperimen akademik** untuk mata kuliah Sains Data (Universitas Mercu Buana) dan **bukan** alat diagnosis medis maupun pengganti pemeriksaan tenaga kesehatan profesional.

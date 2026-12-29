# Portofolio & Tugas Individu — Arjuna Putra Raspati Pinayungan (`41525010139`)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Imbalanced-Learn](https://img.shields.io/badge/Imbalanced--Learn-SMOTE%20%7C%20SMOTENC-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Localhost%20Dashboard-red)

**Branch:** `punyaarjuna`  
**Proyek Kelompok:** Deteksi Dini Risiko Stroke Menggunakan Machine Learning (*Imbalanced Data*) — Kelompok 5  
**Mata Kuliah:** Sains Data (`W152500014`) — Pertemuan 15, Teknik Informatika, Universitas Mercu Buana  
**Dosen Pengampu:** Sukma Wardhana, S.Kom., M.Kom.

---

## 1. Tujuan Branch `punyaarjuna`

Branch ini merupakan **dokumentasi dan portofolio tugas individu** milik **Arjuna Putra Raspati Pinayungan (`41525010139`)** dengan peran **Project Lead & Data Governance** pada Mini Project Kelompok 5.

Kontribusi pribadi saya berfokus pada koordinasi tim, perumusan masalah, tata kelola repositori GitHub publik, penyusunan kamus data ([`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md)), audit reproduktibilitas notebook (*Restart & Run All*), *Error Analysis* pada kasus *False Negative* indeks `#133`, serta penyusunan dokumentasi portofolio dan Lembar Kerja Tugas Mandiri Individu ([`report/LK_Individu_Arjuna_41525010139.pdf`](report/LK_Individu_Arjuna_41525010139.pdf)). Seluruh pekerjaan teknis pemodelan lanjutan dan pengembangan penuh dashboard Streamlit lokal dikerjakan oleh rekan tim sesuai pembagian peran masing-masing.

---

## 2. Tautan Penting Tugas Individu & Kelompok

- **Lembar Kerja Tugas Mandiri Individu (PDF):** [`report/LK_Individu_Arjuna_41525010139.pdf`](report/LK_Individu_Arjuna_41525010139.pdf)
- **Laporan Artikel Ilmiah Kelompok 5 (PDF):** [`report/Artikel_Ilmiah_Kelompok_5_Stroke_Prediction.pdf`](report/Artikel_Ilmiah_Kelompok_5_Stroke_Prediction.pdf)
- **Dokumentasi Folder Report:** [`report/README.md`](report/README.md)
- **Notebook End-to-End:** [`notebook/FINAL_MINI_PROJECT_KELOMPOK_5_STROKE_PREDICTION.ipynb`](notebook/FINAL_MINI_PROJECT_KELOMPOK_5_STROKE_PREDICTION.ipynb)
- **Slide Presentasi / Pitch Deck:** [`slides/Pitch_Deck_Kelompok_5_Stroke_Prediction.pdf`](slides/Pitch_Deck_Kelompok_5_Stroke_Prediction.pdf) ([`.pptx`](slides/Pitch_Deck_Kelompok_5_Stroke_Prediction.pptx))
- **Bukti Screenshot M1 (*Restart & Run All* Colab Pribadi):** [`images/m1-colab-arjuna.png`](images/m1-colab-arjuna.png)
- **Google Colab Pribadi Arjuna (*Restart & Run All*):** https://colab.research.google.com/drive/1ZfFVbrB8do0kKQSr3reJQqMgTuOgNbYG?usp=sharing

---

## 3. Ringkasan Hasil Eksperimen Kelompok 5

Dataset **Stroke Prediction Dataset** ([`data/healthcare-dataset-stroke-data.csv`](data/healthcare-dataset-stroke-data.csv)) berisi **5.110 data** pasien dengan **249 kasus stroke (4,87%)** dan **4.861 kasus tidak stroke (95,13%)** (rasio ~19,5:1). Pada evaluasi **1.022 data uji** (**50 kasus stroke aktual**):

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

- **LR - Baseline:** Accuracy 95,21%, namun Recall hanya **2%** (49 pasien stroke terlewat).
- **LR - SMOTENC:** Recall meningkat menjadi **80%** (40 dari 50 kasus terdeteksi, FN turun menjadi 10), F1-Score tertinggi **0,2410**, dan total biaya risiko terendah pada rasio `FN:FP = 10:1` (342 unit).
- **LR - SMOTE:** ROC-AUC tertinggi sebesar **0,8450** dengan Recall **80%**.

---

## 4. Repository Structure (Branch `punyaarjuna`)

```text
sains-data-mini-project-kelompok-5/ (branch: punyaarjuna)
├── data/
│   ├── healthcare-dataset-stroke-data.csv                      # Dataset Stroke Prediction (5.110 baris)
│   └── DATA_DICTIONARY.md                                      # Kamus data lengkap 12 kolom
├── notebook/
│   └── FINAL_MINI_PROJECT_KELOMPOK_5_STROKE_PREDICTION.ipynb   # Notebook end-to-end (Restart & Run All tested)
├── dashboard/
│   ├── app.py                                                  # Aplikasi Web Lokal Streamlit Interaktif
│   ├── requirements.txt                                        # Dependensi dashboard
│   └── *.csv                                                   # Data metrik, ROC, confusion matrix, threshold
├── report/
│   ├── LK_Individu_Arjuna_41525010139.pdf                      # Lembar Kerja Tugas Mandiri Individu (Arjuna)
│   ├── Artikel_Ilmiah_Kelompok_5_Stroke_Prediction.pdf         # Laporan artikel ilmiah Kelompok 5 (PDF)
│   └── README.md                                               # Dokumentasi isi folder report/
├── slides/
│   ├── Pitch_Deck_Kelompok_5_Stroke_Prediction.pdf             # Slide presentasi (PDF)
│   ├── Pitch_Deck_Kelompok_5_Stroke_Prediction.pptx            # Sumber PowerPoint pitch deck
│   └── README.md                                               # Dokumentasi folder slides/
├── images/
│   ├── 01-cover.webp                                           # Visual carousel 1: Sampul
│   ├── 02-hasil-evaluasi-model.webp                            # Visual carousel 2: Hasil evaluasi model
│   ├── 03-insight-bisnis.webp                                  # Visual carousel 3: 3 insight & rekomendasi
│   ├── m1-colab-arjuna.png                                     # Bukti screenshot M1 Run All Colab (Arjuna)
│   ├── m1_bayu_confusion_matrix_eval.png                       # Visual evaluasi M1 (Bayu)
│   └── linkedin/                                               # Aset visual LinkedIn (PNG & PDF Carousel)
├── .vscode/
│   └── tasks.json                                              # Task launch Streamlit di VS Code
├── requirements.txt                                            # Dependensi utama proyek
├── run_dashboard.bat                                           # Launcher Dashboard Streamlit (Windows)
└── README.md
```

---

## 5. How to Run (Dashboard Streamlit Lokal)

```powershell
# Install dependensi
pip install -r requirements.txt
# atau: pip install -r dashboard/requirements.txt

# Jalankan dashboard Streamlit
streamlit run dashboard/app.py
```

Atau jalankan langsung [`run_dashboard.bat`](run_dashboard.bat) di Windows.

---

## 6. Contributors & Roles (Kelompok 5)

| No | Nama & NIM | Peran |
|---:|---|---|
| 1 | **Arjuna Putra Raspati Pinayungan** (`41525010139`) | Project Lead & Data Governance |
| 2 | **Bayu Samudra B** (`41525010020`) | Machine Learning Modeler & Full-Stack Dashboard Developer |
| 3 | **Valiant Tegar Pratomo** (`41525010168`) | Data Analyst (EDA & Statistik) |
| 4 | **Pandu Pratama** (`41525010045`) | Data Engineer & Preprocessing |
| 5 | **Muhammad Hafiz Azvi** (`41525010108`) | Dashboard & Scientific Writer |

---

## 7. Disclaimer

Seluruh hasil pemodelan dan dashboard pada branch ini merupakan **eksperimen akademik** untuk mata kuliah Sains Data (Universitas Mercu Buana) dan **bukan** alat diagnosis medis maupun pengganti pemeriksaan tenaga kesehatan profesional.

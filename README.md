# Deteksi Dini Risiko Stroke Menggunakan Machine Learning (Imbalanced Data)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Imbalanced-Learn](https://img.shields.io/badge/Imbalanced--Learn-SMOTE%20%7C%20SMOTENC-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)

**Mini Project Sains Data (W152500014) – Pertemuan 15**  
**Kelompok 5 – Teknik Informatika, Fakultas Ilmu Komputer, Universitas Mercu Buana**

---

## 1. Business Problem

Pada dataset kesehatan berskala populasi, kasus positif stroke merupakan kelas minoritas yang sangat kecil dibandingkan kasus tidak stroke (4,87% vs 95,13%). Model klasifikasi konvensional yang hanya mengejar **Accuracy** berisiko mengabaikan pasien berisiko tinggi sehingga menghasilkan banyak **False Negative** (*kecolongan*).

Proyek ini membangun alur kerja *end-to-end* untuk membandingkan strategi penanganan *imbalanced data* (**Class Weight**, **SMOTE**, dan **SMOTENC**) pada **Logistic Regression** dan **Random Forest**, serta menerjemahkan *Confusion Matrix* ke dalam analisis risiko biaya relatif (**FN vs FP**).

---

## 2. Dataset & Kamus Data

Dataset yang digunakan adalah **Stroke Prediction Dataset** (Kaggle) pada berkas [`data/healthcare-dataset-stroke-data.csv`](data/healthcare-dataset-stroke-data.csv):

- **Ukuran:** 5.110 baris × 12 kolom (10 fitur prediktor setelah kolom `id` dihapus, 1 target `stroke`)
- **Distribusi Target:** `0` (Tidak Stroke) = 4.861 (95,13%) | `1` (Stroke) = 249 (4,87%) — rasio ~19,5:1
- **Kualitas Data:** 0 baris duplikat; 201 *missing values* pada kolom `bmi` (diimputasi dengan median pada *pipeline* pelatihan)
- **Kamus Data Lengkap:** lihat [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md)

---

## 3. Key Results

Evaluasi dilakukan pada **1.022 data uji** (20% stratified split; **50 kasus stroke aktual**):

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
2. **Dampak Penanganan Imbalance:** `LR - SMOTENC` dan `LR - SMOTE` meningkatkan Recall dari **0,02 menjadi 0,80** (mendeteksi 40 dari 50 kasus stroke; FN turun dari 49 menjadi 10).
3. **Trade-off & Risiko Biaya:** `LR - SMOTENC` unggul pada F1-Score (`0,2410`), sedangkan `LR - SMOTE` memiliki ROC-AUC tertinggi (`0,8450`). Pada rasio biaya kesalahan `FN:FP = 10:1` dan `20:1`, model dengan Recall tinggi menekan total biaya risiko secara signifikan dibandingkan baseline.

---

## 4. Repository Structure

```text
sains-data-mini-project-kelompok-5/
├── data/
│   ├── healthcare-dataset-stroke-data.csv   # Dataset Stroke Prediction (5.110 baris)
│   └── DATA_DICTIONARY.md                   # Kamus data lengkap 12 kolom
├── notebook/
│   └── FINAL_MINI_PROJECT_KELOMPOK_5_STROKE_PREDICTION.ipynb  # Notebook end-to-end (Restart & Run All tested)
├── web/
│   ├── index.html                           # Portal Website Full-Stack Modern (Deploy-ready Vercel / GitHub Pages)
│   ├── styles.css                           # Styling responsif dark-analytics
│   ├── app.js                               # Chart.js interaktif, Threshold/Cost Simulator & Edge Inference
│   ├── server.py                            # Backend Python (Starlette + Uvicorn) Live ML API
│   └── data.json                            # Dataset agregasi, 10 model metrik, ROC, error M2 & bobot LR-SMOTENC
├── dashboard/
│   ├── app.py                               # Aplikasi Web Analisis & Dashboard Lokal Interaktif (Streamlit 7 modul)
│   ├── requirements.txt                     # Dependensi dashboard & ML lokal
│   └── *.csv                                # Tabel metrik, ROC, confusion matrix, threshold
├── requirements.txt                         # Dependensi utama (Web + Streamlit + ML)
├── vercel.json                              # Konfigurasi deploy website ke Vercel
├── run_web.bat                              # Launcher 1-klik Website Full-Stack (http://localhost:8000)
├── run_dashboard.bat                        # Launcher 1-klik Dashboard Streamlit (http://localhost:8501)
├── report/
│   ├── Artikel_Ilmiah_Kelompok_5_Stroke_Prediction.pdf        # Laporan artikel ilmiah (10–15 halaman)
│   ├── Artikel_Ilmiah_Kelompok_5_Stroke_Prediction.docx       # Sumber Word artikel ilmiah
│   ├── Lembar_Kerja_Mini_Project_Sains_Data_Kelompok_5.pdf    # Lembar Kerja Pertemuan 15
│   ├── Lembar_Kerja_Mini_Project_Sains_Data_Kelompok_5.docx   # Sumber Word Lembar Kerja
│   ├── LK_Individu_Bayu_41525010020.md                        # Jawaban Tugas Mandiri Individu (Bayu Samudra B)
│   └── LK_Individu_Bayu_41525010020.docx                      # Versi Word Tugas Mandiri Individu (Bayu Samudra B)
├── slides/
│   ├── Pitch_Deck_Kelompok_5_Stroke_Prediction.pdf            # Slide presentasi (8–12 slide)
│   └── Pitch_Deck_Kelompok_5_Stroke_Prediction.pptx           # Sumber PowerPoint pitch deck
├── images/
│   ├── 01-cover.webp                        # Visual carousel 1: Sampul
│   ├── 02-hasil-evaluasi-model.webp         # Visual carousel 2: Hasil evaluasi 8 model
│   └── 03-insight-bisnis.webp               # Visual carousel 3: 3 insight & rekomendasi
└── README.md
```

---

## 5. How to Run & Deploy Website (Terminal VS Code)

### Opsi A — Menjalankan Website Full-Stack Lokal (Python API + Web UI)
Jalankan dari terminal VS Code di folder proyek:

```powershell
# 1. Install dependensi (cukup sekali)
pip install -r requirements.txt

# 2. Jalankan server website lokal (atau klik ganda run_web.bat)
.\.venv\Scripts\python.exe web\server.py
```
Buka browser di **`http://localhost:8000`**.

### Opsi B — Menjalankan Dashboard Streamlit Lokal
```powershell
.\.venv\Scripts\streamlit.exe run dashboard\app.py
```
Buka browser di **`http://localhost:8501`**.

### Opsi C — Deploy Website ke Publik (Vercel — 1 Perintah di Terminal VS Code)
Folder `web/` dilengkapi *client-side inference* (bobot eksak `LR - SMOTENC`) dan `vercel.json`, sehingga langsung dapat di-deploy sebagai website publik gratis:

```powershell
npx vercel --prod
```

---

## 6. Contributors & Roles (Kelompok 5)

| No | Nama & NIM | Peran | Tanggung Jawab Utama |
|---:|---|---|---|
| 1 | **Arjuna Putra Raspati Pinayungan** (`41525010139`) | Project Lead & Data Governance | Koordinasi proyek, perumusan masalah, integrasi hasil, manajemen GitHub, & tata kelola pengerjaan |
| 2 | **Bayu Samudra B** (`41525010020`) | Machine Learning Modeler & Full-Stack Web Developer | Pembangunan, pelatihan, & evaluasi Logistic Regression, Decision Tree, dan Random Forest (Class Weight, SMOTE, SMOTENC), Error Analysis, serta pengembangan website & dashboard lokal |
| 3 | **Valiant Tegar Pratomo** (`41525010168`) | Data Analyst (EDA & Statistik) | Eksplorasi data (EDA), statistik deskriptif, analisis distribusi kelas, & interpretasi temuan |
| 4 | **Pandu Pratama** (`41525010045`) | Data Engineer & Preprocessing | Pemeriksaan kualitas data, imputasi missing value, encoding, scaling, & pembagian data |
| 5 | **Muhammad Hafiz Azvi** (`41525010108`) | Scientific Writer & Revisi Laporan | Penyusunan & revisi laporan artikel ilmiah, ringkasan rekomendasi, & materi presentasi |

---

## 7. Disclaimer

Seluruh hasil pemodelan dan dashboard dalam repositori ini merupakan **eksperimen akademik** untuk mata kuliah Sains Data (Universitas Mercu Buana) dan **bukan** alat diagnosis medis maupun pengganti pemeriksaan tenaga kesehatan profesional.

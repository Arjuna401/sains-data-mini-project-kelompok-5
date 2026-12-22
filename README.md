
# Deteksi Dini Risiko Stroke Menggunakan Machine Learning

**Mini Project Sains Data – Pertemuan 15**  
**Kelompok 5 – Universitas Mercu Buana**

## 1. Deskripsi Proyek

Proyek ini bertujuan untuk mengembangkan model Machine Learning yang dapat membantu mendeteksi risiko stroke berdasarkan karakteristik kesehatan dan demografi seseorang.

Fokus utama penelitian adalah menangani ketidakseimbangan kelas (*imbalanced data*), karena jumlah data pasien yang tidak mengalami stroke jauh lebih banyak dibandingkan pasien yang mengalami stroke.

Penelitian membandingkan beberapa model dan teknik penanganan ketidakseimbangan data untuk mengetahui model yang mampu mengenali kasus stroke dengan lebih baik.

## 2. Tujuan Penelitian

1. Menganalisis ketidakseimbangan kelas pada dataset stroke.
2. Membandingkan performa Logistic Regression dan Random Forest.
3. Menguji teknik Class Weight, SMOTE, dan SMOTENC.
4. Mengevaluasi model menggunakan Accuracy, Precision, Recall, F1-Score, dan ROC-AUC.
5. Menganalisis kesalahan prediksi melalui Confusion Matrix.
6. Menghitung dampak biaya relatif dari False Positive dan False Negative.

## 3. Dataset

Dataset yang digunakan adalah **Stroke Prediction Dataset** dari Kaggle.

- Jumlah data: 5.110 baris
- Jumlah kolom: 12
- Target: `stroke`
- Data tidak mengalami stroke (0): 4.861
- Data mengalami stroke (1): 249
- Proporsi kelas minoritas: sekitar 4,87%
- Missing value: 201 pada kolom `bmi`

Dataset disimpan pada folder `data/`.

## 4. Metode Penelitian

Tahapan penelitian mengikuti Data Science Lifecycle:

1. Data Understanding
2. Data Preparation
3. Exploratory Data Analysis (EDA)
4. Modeling
5. Evaluation
6. Analisis Risiko dan Rekomendasi

## 5. Model Machine Learning

Delapan konfigurasi model yang dibandingkan:

- Logistic Regression – Baseline
- Logistic Regression – Class Weight
- Logistic Regression – SMOTE
- Random Forest – Baseline
- Random Forest – Class Weight
- Random Forest – SMOTE
- Logistic Regression – SMOTENC
- Random Forest – SMOTENC

Evaluasi menggunakan Accuracy, Precision, Recall, F1-Score, dan ROC-AUC.

## 6. Hasil Evaluasi Model

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| LR - Baseline | 0.9521 | 1.0000 | 0.0200 | 0.0392 | 0.8417 |
| LR - Class Weight | 0.7456 | 0.1379 | 0.8000 | 0.2353 | 0.8437 |
| LR - SMOTE | 0.7515 | 0.1408 | 0.8000 | 0.2395 | 0.8450 |
| RF - Baseline | 0.9481 | 0.2857 | 0.0400 | 0.0702 | 0.7862 |
| RF - Class Weight | 0.9501 | 0.0000 | 0.0000 | 0.0000 | 0.7614 |
| RF - SMOTE | 0.9207 | 0.1220 | 0.1000 | 0.1099 | 0.7432 |
| LR - SMOTENC | 0.7534 | 0.1418 | 0.8000 | 0.2410 | 0.8373 |
| RF - SMOTENC | 0.8943 | 0.1778 | 0.3200 | 0.2286 | 0.7828 |

**Temuan awal:** Logistic Regression dengan SMOTE menghasilkan Recall 0,80 dan F1-Score 0,2395. Sementara itu, Logistic Regression Baseline memiliki Accuracy tertinggi, tetapi Recall hanya 0,02. Hal ini menunjukkan bahwa Accuracy saja tidak cukup untuk mengevaluasi model pada dataset yang tidak seimbang.

## 7. Struktur Repository

```text
sains-data-mini-project-kelompok-5/
├── data/
│   └── healthcare-dataset-stroke-data.csv
├── notebook/
│   └── FINAL_MINI_PROJECT_KELOMPOK_5_STROKE_PREDICTION.ipynb
├── report/
├── slides/
├── dashboard/
└── README.md
```

## 8. Pembagian Tugas Kelompok

1. Anggota 1 – Project Leader
2. Anggota 2 – Data Analyst
3. Anggota 3 – Data Preprocessing
4. Anggota 4 – Machine Learning
5. Anggota 5 – Dashboard & Report

## 9. Tools dan Teknologi

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- Matplotlib
- Seaborn
- GitHub

## 10. Kesimpulan Sementara

Penelitian menunjukkan bahwa penanganan imbalanced data berpengaruh terhadap kemampuan model dalam mendeteksi kasus stroke.

Model dengan Accuracy tinggi belum tentu mampu mengenali pasien yang mengalami stroke. Oleh karena itu, Recall, Precision, F1-Score, ROC-AUC, serta analisis biaya kesalahan prediksi perlu dipertimbangkan secara bersamaan.

Hasil penelitian ini merupakan eksperimen akademik dan bukan alat diagnosis medis.

---

**Universitas Mercu Buana**  
**Mata Kuliah: Sains Data**  
**Mini Project Pertemuan 15 – Kelompok 5**

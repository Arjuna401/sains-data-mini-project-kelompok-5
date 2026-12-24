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
| **Tautan Repositori GitHub** | https://github.com/Arjuna401/sains-data-mini-project-kelompok-5 |
| **Tautan Google Colab Pribadi (Restart & Run All)** | https://colab.research.google.com/drive/1ZfFVbrB8do0kKQSr3reJQqMgTuOgNbYG?usp=sharing |

---

## M1. Audit & Reproduksi Kode (Sub-CPMK 31.1 & 43.1)

Saya telah menjalankan ulang seluruh sel notebook proyek kelompok (*Restart & Run All*) pada Google Colab pribadi hingga selesai tanpa error. Metrik utama yang diperhatikan adalah **Recall** kelas stroke pada model **Logistic Regression dengan SMOTENC**, yaitu **0,80 (80%)**.

Berdasarkan *confusion matrix* pada **1.022 data uji** (50 kasus stroke aktual), model memperoleh **TP = 40** dan **FN = 10**. Artinya, model berhasil mengenali 40 pasien berisiko stroke lebih awal, sedangkan 10 kasus masih terlewat (*False Negative*). Dalam konteks layanan kesehatan, Recall yang tinggi penting untuk menekan pasien berisiko yang lolos dari proses penyaringan awal dibandingkan model baseline (`LR - Baseline` hanya memiliki Recall `0,02` dan melewatkan `49` pasien). Namun, model juga menghasilkan **242 False Positive** sehingga hasil prediksi tetap harus diverifikasi melalui pemeriksaan tenaga kesehatan dan bukan merupakan diagnosis klinis.

**Bukti Hasil Restart & Run All di Google Colab Pribadi (Tabel Perbandingan Final 8 Model):**

![Bukti Restart & Run All Colab Pribadi](../images/m1-colab-arjuna.png)

---

## M2. Analisis Kritis & 1 Kasus Kegagalan Model (Sub-CPMK 41.1 & 62.1)

- **Model yang dianalisis:** Logistic Regression + SMOTE
- **Baris data uji yang salah diprediksi:** Indeks **133**
- **Profil data:** Perempuan berusia `38` tahun, `hypertension = 0`, `heart_disease = 0`, `ever_married = Yes`, `work_type = Private`, `Residence_type = Rural`, `avg_glucose_level = 101,45`, nilai `bmi` kosong, dan `smoking_status = formerly smoked`.
- **Label aktual vs prediksi:** Aktual `1` (stroke), diprediksi `0` (tidak stroke) dengan probabilitas stroke `0,1364` (**False Negative**).

**Dugaan Penyebab Teknis:**  
Karakteristik pasien pada baris indeks `133` tidak cukup kuat menyerupai pola mayoritas kasus stroke yang dipelajari model. Usia `38` tahun tergolong relatif muda dibandingkan mayoritas pasien stroke dalam dataset, tidak terdapat riwayat hipertensi maupun penyakit jantung, dan nilai `bmi` yang kosong diimputasi menggunakan median global sehingga menghilangkan sinyal risiko individual. Selain itu, Logistic Regression merupakan model linier sehingga kombinasi fitur dengan nilai berisiko rendah menghasilkan skor probabilitas jauh di bawah ambang klasifikasi `0,50`. Meskipun SMOTE menambah sampel sintetis kelas minoritas pada data latih, tidak semua variasi kasus minoritas berprofil atipikal dapat tertangkap.

**Usulan Perbaikan Konkret:**  
Melakukan penyesuaian *threshold* klasifikasi menggunakan data validasi terpisah (misalnya menguji rentang *threshold* `0,30` hingga `0,10` berdasarkan rasio biaya `FN:FP`) serta menambahkan fitur interaksi non-linier agar profil pasien muda dengan kombinasi risiko tertentu dapat terdeteksi lebih sensitif.

---

## M3. Log Kontribusi & Refleksi Mandiri (200–300 Kata) (Sub-CPMK 71.1 & 72.1)

Kontribusi murni saya dalam Mini Project Kelompok 5 adalah memimpin koordinasi pengerjaan tim, mengelola repositori GitHub publik (`https://github.com/Arjuna401/sains-data-mini-project-kelompok-5`), merumuskan masalah bisnis, serta ikut mengembangkan dan mengaudit eksperimen pemodelan pada berkas [`notebook/FINAL_MINI_PROJECT_KELOMPOK_5_STROKE_PREDICTION.ipynb`](../notebook/FINAL_MINI_PROJECT_KELOMPOK_5_STROKE_PREDICTION.ipynb) (khususnya integrasi delapan konfigurasi model Logistic Regression dan Random Forest dengan Class Weight, SMOTE, dan SMOTENC, visualisasi kurva ROC, *confusion matrix*, dan analisis biaya relatif `FN:FP`), serta melengkapi modul simulasi biaya risiko pada [`dashboard/app.py`](../dashboard/app.py) dan dokumentasi [`README.md`](../README.md).

Kendala tersulit yang saya hadapi adalah memastikan urutan eksekusi sel dan alur preprocessing khusus SMOTENC berjalan konsisten tanpa error saat *Restart & Run All*. Saya sempat mengalami `NameError` karena variabel preprocessing khusus SMOTENC belum didefinisikan sebelum dipanggil pada pipeline model, serta terdapat sel duplikat dan path *hardcode* `/content/` yang hanya berjalan di Colab. Saya mengatasinya dengan membersihkan sel duplikat, mengimpor `OrdinalEncoder` langsung pada blok SMOTENC, serta menambahkan deteksi path portabel agar notebook berjalan mulus baik di Google Colab maupun lokal.

Pelajaran utama yang saya peroleh dari *Data Science Lifecycle* adalah setiap tahapan saling bergantung. Pada kasus data tidak seimbang (`4,87%` stroke), akurasi tinggi (`95,21%`) tidak berarti apa-apa jika model gagal mendeteksi kelas minoritas. Evaluasi harus disesuaikan dengan konsekuensi kesalahan bisnis (`FN` vs `FP`) dan diterjemahkan secara realistis dengan tetap menyadari bahwa model ini merupakan alat skrining akademik, bukan diagnosis medis.

---

## M4. Portofolio LinkedIn (Standar Industri / Nilai Tambah)

> Draf siap posting (disertai 3 gambar carousel 1:1 pada folder `images/`):

Bagaimana model Machine Learning dengan akurasi **95,21%** bisa tetap kecolongan **49 dari 50 pasien berisiko stroke** hanya karena salah memilih metrik evaluasi?

Dalam mini project mata kuliah Sains Data di Universitas Mercu Buana, saya bersama tim **Kelompok 5** membangun sistem deteksi dini risiko stroke menggunakan **Stroke Prediction Dataset** (`5.110` pasien, `4,87%` kasus stroke).
- Melakukan EDA & *preprocessing pipeline* tanpa *data leakage* (*stratified split* 80:20, `1.022` data uji).
- Membandingkan 8 konfigurasi Logistic Regression vs Random Forest (Baseline, Class Weight, SMOTE, SMOTENC).
- Menerjemahkan *Confusion Matrix* ke simulasi biaya risiko `FN:FP` (`1:1` hingga `20:1`) & membangun dashboard Streamlit.

**Hasil Utama (`1.022` Data Uji, `50` Kasus Stroke):**
- **LR - Baseline:** Accuracy `95,21%` | Recall `2%` (`49` pasien kecolongan).
- **LR - SMOTENC:** Recall melonjak ke `80%` (`40` terdeteksi, `FN` turun ke `10`) | F1-Score tertinggi `0,2410`.
- **LR - SMOTE:** ROC-AUC tertinggi `0,8450` | Recall `80%`.

**Pelajaran terbesar (Project Lead):** Akurasi tinggi tidak cukup pada data tidak seimbang; evaluasi harus selaras dengan dampak risiko kesalahan.

GitHub: https://github.com/Arjuna401/sains-data-mini-project-kelompok-5  
#DataScience #MachineLearning #PortfolioProject #Python #ImbalancedData #StrokePrediction #UniversitasMercuBuana

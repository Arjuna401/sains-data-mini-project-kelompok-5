# Lembar Kerja Tugas Mandiri Individu — Pertemuan 15

**Mata Kuliah:** Sains Data (Kode: W152500014)  
**Program Studi / Fakultas:** Teknik Informatika / Fakultas Ilmu Komputer — Universitas Mercu Buana  
**Dosen Pengampu:** Sukma Wardhana, S.Kom., M.Kom.  
**Kelompok:** Kelompok 5 — Deteksi Dini Risiko Stroke Menggunakan Machine Learning (*Imbalanced Data*)

---

## Identitas Individu

| Komponen | Isian |
|---|---|
| **Nama Lengkap** | Bayu Samudra B |
| **NIM** | 41525010020 |
| **Peran** | Machine Learning Modeler *(serta Pengembang Dashboard Web Lokal)* |
| **Tautan Google Colab Pribadi (Restart & Run All)** | `[LINK_COLAB_PRIBADI_BAYU]` |
| **Tautan Repositori GitHub (Branch Kerja)** | https://github.com/Arjuna401/sains-data-mini-project-kelompok-5/tree/punyabayu |
| **Tautan Repositori Utama Kelompok 5** | https://github.com/Arjuna401/sains-data-mini-project-kelompok-5 |

---

## M1. Audit & Reproduksi Kode (Sub-CPMK 31.1 & 43.1)

### Bukti Tangkapan Layar Hasil Restart & Run All (Colab Pribadi)

> **[TEMPELKAN SCREENSHOT CONFUSION MATRIX / TABEL EVALUASI 8+2 MODEL HASIL RESTART & RUN ALL GOOGLE COLAB PRIBADI BAYU DI SINI]**
>
> *Panduan cepat untuk Bayu sebelum unggah ke LMS:*
> 1. Buka `notebook/FINAL_MINI_PROJECT_KELOMPOK_5_STROKE_PREDICTION.ipynb` dari branch `punyabayu` di Google Colab pribadi Anda.
> 2. Upload file `data/healthcare-dataset-stroke-data.csv` ke `/content/` (atau mount Drive/clone repo).
> 3. Klik **Runtime → Restart session and run all**, pastikan seluruh sel berjalan hingga selesai tanpa error.
> 4. Ambil tangkapan layar pada bagian **Confusion Matrix 8 Model** atau **Tabel Final Perbandingan Model**, tempelkan pada bagian ini di berkas `.docx`, lalu ganti `[LINK_COLAB_PRIBADI_BAYU]` dengan tautan share Colab Anda.

### Ringkasan Angka Evaluasi Utama (Data Uji: 1.022 Pasien | 50 Kasus Stroke Aktual)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TN | FP | FN (Kecolongan) | TP (Terdeteksi) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LR - Baseline | 0,9521 | 1,0000 | 0,0200 | 0,0392 | 0,8417 | 972 | 0 | 49 | 1 |
| LR - Class Weight | 0,7456 | 0,1379 | 0,8000 | 0,2353 | 0,8437 | 722 | 250 | 10 | 40 |
| LR - SMOTE | 0,7515 | 0,1408 | 0,8000 | 0,2395 | **0,8450** | 728 | 244 | 10 | 40 |
| RF - Baseline | 0,9481 | 0,2857 | 0,0400 | 0,0702 | 0,7862 | 967 | 5 | 48 | 2 |
| RF - Class Weight | 0,9501 | 0,0000 | 0,0000 | 0,0000 | 0,7614 | 971 | 1 | 50 | 0 |
| RF - SMOTE | 0,9207 | 0,1220 | 0,1000 | 0,1099 | 0,7432 | 936 | 36 | 45 | 5 |
| **LR - SMOTENC** | 0,7534 | 0,1418 | **0,8000** | **0,2410** | 0,8373 | 730 | 242 | **10** | **40** |
| RF - SMOTENC | 0,8943 | 0,1778 | 0,3200 | 0,2286 | 0,7828 | 898 | 74 | 34 | 16 |
| DT - Baseline *(Pembanding)* | 0,9119 | 0,1552 | 0,1800 | 0,1667 | 0,5648 | 923 | 49 | 41 | 9 |
| DT - Class Weight *(Pembanding)* | 0,9295 | 0,1562 | 0,1000 | 0,1220 | 0,5361 | 945 | 27 | 45 | 5 |

### Penjelasan Metrik dalam Bahasa Bisnis

Metrik evaluasi utama yang menjadi acuan bisnis pada kasus skrining risiko stroke adalah **Recall kelas positif (stroke)** beserta rincian **Confusion Matrix** pada model kandidat utama **`LR - SMOTENC`**, yang menghasilkan **TP = 40**, **FN = 10**, **FP = 242**, dan **TN = 730** dari total 1.022 pasien uji (50 pasien stroke aktual).

- **Makna True Positive (TP = 40) & Recall = 0,80 (80%):** Dari 50 pasien yang benar-benar mengalami stroke, sistem skrining berhasil menangkap **40 pasien sejak dini** untuk segera diprioritaskan menjalani pemeriksaan klinis lanjutan oleh dokter. Bandingkan dengan `LR - Baseline` yang tampak sangat bagus di atas kertas dengan Accuracy **95,21%**, tetapi hanya menangkap **1 pasien (Recall 2%)** dan melewatkan 49 pasien lainnya.
- **Makna False Negative (FN = 10 — "Kecolongan"):** Hanya tersisa **10 pasien stroke** yang lolos dari deteksi awal — turun **79,6%** dibandingkan `LR - Baseline` (49 kasus kecolongan) dan jauh lebih rendah dibanding `DT - Baseline` (41 FN) maupun `RF - SMOTENC` (34 FN). Dalam layanan kesehatan, menekan FN adalah prioritas utama karena keterlambatan penanganan stroke berdampak fatal dan berbiaya jauh lebih besar.
- **Makna False Positive (FP = 242) & Konsekuensi Operasional:** Sebanyak 242 pasien yang sebenarnya tidak stroke ikut ditandai berisiko sehingga membutuhkan verifikasi medis tambahan (konsultasi/tes lanjutan). Meskipun menimbulkan tambahan beban pemeriksaan, `LR - SMOTENC` mencatat jumlah FP paling rendah di antara seluruh varian Logistic Regression ber-Recall 80% (`LR - Class Weight` = 250 FP; `LR - SMOTE` = 244 FP) serta memberikan total biaya risiko relatif terendah pada rasio biaya `FN:FP = 10:1` (342 unit) dan `20:1` (442 unit).
- **Batasan Bisnis:** Model ini diposisikan murni sebagai **alat bantu skrining awal (triage)** untuk membantu prioritas pemeriksaan, bukan sebagai alat diagnosis klinis pengganti dokter.

---

## M2. Analisis Kritis & 1 Kasus Kegagalan Model (Sub-CPMK 41.1 & 62.1)

### Identitas Kasus Salah Prediksi yang Dipilih

- **Model yang Dianalisis:** `LR - SMOTENC` *(terverifikasi juga gagal pada `RF - SMOTENC`)*
- **Baris Data Uji:** **Indeks `94`** (`patient_id = 54385`) — *berbeda dari indeks `133` yang dianalisis oleh Arjuna*
- **Jenis Kesalahan:** **False Negative (FN)**
- **Label Aktual:** `1` (Stroke) | **Prediksi Model:** `0` (Tidak Stroke)
- **Probabilitas Prediksi Stroke:** **`0,1857`** pada `LR - SMOTENC` *(dan `0,0550` pada `RF - SMOTENC`)*

| Fitur | Nilai pada Indeks `94` (`ID 54385`) |
|---|---|
| `gender` | `Male` |
| `age` | `45,0` tahun |
| `hypertension` | `0` (Tidak) |
| `heart_disease` | `0` (Tidak) |
| `ever_married` | `Yes` |
| `work_type` | `Private` |
| `Residence_type` | `Rural` |
| `avg_glucose_level` | `64,14` mg/dL |
| `bmi` | `29,4` *(overweight, tanpa missing value)* |
| `smoking_status` | `never smoked` |

### Dugaan Penyebab Teknis

Kesalahan *False Negative* pada data uji indeks `94` (probabilitas stroke hanya `0,1857` pada `LR - SMOTENC`, jauh di bawah ambang keputusan `0,50`) terjadi akibat kombinasi keterbatasan representasi fitur, sifat linier model, dan distribusi kelas minoritas yang heterogen. Secara statistik, koefisien positif paling dominan pada model Logistic Regression untuk kelas stroke berasal dari variabel usia lanjut (rata-rata usia pasien stroke pada dataset adalah sekitar 67,7 tahun), riwayat hipertensi, riwayat penyakit jantung, serta kadar glukosa darah tinggi (rata-rata pasien stroke sekitar 132,5 mg/dL). Sebaliknya, pasien pada indeks `94` masih berusia produktif (`45 tahun`), tidak memiliki catatan hipertensi (`0`) maupun penyakit jantung (`0`), tidak pernah merokok (`never smoked`), serta memiliki kadar glukosa rendah (`64,14 mg/dL`). Satu-satunya indikator risiko moderat yang terlihat hanyalah nilai `bmi = 29,4` (*overweight* mendekati obesitas), namun bobot linier fitur `bmi` jauh lebih lemah dibandingkan efek penekan dari usia dan glukosa rendah. Selain itu, meskipun teknik `SMOTENC` menambah sampel sintetis kelas stroke melalui interpolasi tetangga terdekat pada fitur kontinu dan modus pada fitur kategorikal berkode ordinal, sampel sintetis tetap terkonsentrasi di sekitar klaster pasien stroke tipikal (usia lanjut berkomorbiditas) sehingga kasus stroke atipikal usia menengah tetap terisolasi di wilayah keputusan kelas negatif—terbukti bahkan `RF - SMOTENC` pun gagal menangkap pasien ini dengan probabilitas `0,0550`. Terakhir, dataset tidak memuat variabel klinis penting seperti tekanan darah sistolik/diastolik kontinu, kadar kolesterol LDL, maupun riwayat stroke keluarga yang sering menjadi pemicu stroke pada usia produktif.

### 1 Usulan Perbaikan Konkret

Menerapkan **optimasi ambang klasifikasi (*cost-sensitive threshold tuning*) yang digabungkan dengan kalibrasi probabilitas (*Platt Scaling / CalibratedClassifierCV*) dan *feature engineering* interaksi risiko non-linier** (seperti rasio `age_x_bmi`, indikator kategori BMI klinis, serta penambahan fitur tekanan darah kontinu dan profil lipid pada fase pengumpulan data lanjutan) yang divalidasi secara ketat menggunakan **Stratified 5-Fold Cross-Validation pada data latih** (bukan pada data uji untuk mencegah *data leakage*). Dengan mengoptimalkan ambang batas berdasarkan fungsi biaya asimetris `FN:FP` serta menguji model *gradient boosting* berbobot biaya (*LightGBM/XGBoost* dengan `scale_pos_weight`), model diharapkan lebih mampu memisahkan sub-populasi pasien berisiko atipikal secara terkalibrasi tanpa mengorbankan kestabilan *Precision*.

---

## M3. Log Kontribusi & Refleksi Mandiri (Sub-CPMK 71.1 & 72.1)

Kontribusi murni yang saya kerjakan dalam Mini Project Kelompok 5 berfokus pada pembangunan modul pemodelan *Machine Learning* pada berkas `notebook/FINAL_MINI_PROJECT_KELOMPOK_5_STROKE_PREDICTION.ipynb` serta pengembangan program analisis dan dashboard berbasis web lokal interaktif pada `dashboard/app.py` (branch `punyabayu`). Pada notebook, saya membangun dan membandingkan algoritma **Logistic Regression** dan **Random Forest** pada skenario *Baseline*, *Class Weight*, *SMOTE*, dan *SMOTENC*, menambahkan eksperimen pembanding **DecisionTreeClassifier** (*Baseline* dan `class_weight='balanced'`) agar sesuai spesifikasi Kelompok 5, serta menyusun fungsi *Error Analysis* untuk membedah tiga kasus salah prediksi selain indeks 133. Selain itu, saya mengubah dashboard lokal agar menjalankan seluruh pelatihan, simulasi *threshold*, analisis biaya `FN:FP`, eksplorasi *error*, dan simulasi prediksi pasien secara langsung tanpa bergantung pada Google Colab saat presentasi.

Kendala tersulit yang saya hadapi adalah mengintegrasikan *SMOTENC* ke dalam *pipeline* tanpa menimbulkan *data leakage* maupun ketidaksesuaian indeks kolom kategorikal. Pada percobaan awal, penggunaan `OneHotEncoder` sebelum *SMOTENC* memecah kolom kategorikal menjadi banyak kolom biner sehingga posisi indeks kategorikal bergeser dan sintesis data minoritas menjadi tidak valid. Saya mengatasinya dengan merancang `preprocessor_smotenc` terpisah berbasis `OrdinalEncoder` serta membungkus seluruh langkah ke dalam `imblearn.pipeline.Pipeline` agar imputasi, penskalaan, dan *oversampling* hanya dipelajari pada data latih.

Pengalaman ini mengubah pemahaman saya mengenai *Data Science Lifecycle*: akurasi 95% tidak bermakna bila gagal menyelamatkan pasien berisiko. Setiap tahap—mulai dari tata kelola *pipeline* anti-*leakage*, pemilihan metrik berbasis biaya risiko, *error analysis*, hingga penyajian lewat aplikasi web lokal—saling menentukan nilai nyata sebuah solusi sains data.

---

## M4. Draf Postingan LinkedIn — Versi Peran ML Modeler (Siap Copy-Paste)

> **Catatan Visual Carousel (folder `images/`):**
> 1. `images/01-cover.webp` (Sampul berbasis dampak bisnis)
> 2. `images/02-hasil-evaluasi-model.webp` (Perbandingan metrik model)
> 3. `images/03-insight-bisnis.webp` (3 poin insight & rekomendasi bisnis)

---

Bagaimana sebuah model Machine Learning dengan **Accuracy 95,21%** justru gagal mendeteksi **49 dari 50 pasien berisiko stroke**?

Di dunia nyata, data medis hampir selalu ekstrem tidak seimbang (*imbalanced data*). Pada Mini Project mata kuliah Sains Data di **Universitas Mercu Buana**, saya bersama **Kelompok 5** mengerjakan studi kasus deteksi dini risiko stroke menggunakan *Stroke Prediction Dataset* (5.110 pasien, hanya **4,87%** kasus stroke — rasio 19,5:1).

Sebagai **Machine Learning Modeler & pengembang dashboard web lokal**, berikut pendekatan teknis yang saya bangun:
- Merancang *preprocessing pipeline* anti-*data leakage* (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, dan `OrdinalEncoder` khusus SMOTENC) di dalam `imblearn.pipeline` pada *stratified split* 80:20 (1.022 data uji, 50 kasus stroke aktual).
- Membandingkan **Logistic Regression**, **Random Forest**, dan pembanding **Decision Tree** pada strategi **Baseline**, **Class Weight**, **SMOTE**, dan **SMOTENC**.
- Melakukan *Error Analysis* mendalam pada kasus *False Negative* atipikal (indeks 94, pasien usia 45 tahun tanpa komorbiditas tercatat) serta membangun **program analisis & dashboard web lokal (Streamlit)** untuk simulasi *threshold*, analisis biaya risiko `FN:FP`, hingga demo prediksi pasien secara *real-time* tanpa perlu membuka Colab.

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

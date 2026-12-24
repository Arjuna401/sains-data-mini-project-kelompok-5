# Kamus Data (Data Dictionary) — Stroke Prediction Dataset

- **Berkas:** `data/healthcare-dataset-stroke-data.csv`
- **Sumber:** Kaggle — Stroke Prediction Dataset (`fedesoriano/stroke-prediction-dataset`)
- **Ukuran:** 5.110 baris × 12 kolom (1 kolom ID, 10 fitur prediktor, 1 kolom target `stroke`)
- **Duplikat:** 0 baris duplikat
- **Missing Value:** 201 nilai `N/A` pada kolom `bmi` (3,93%)

## Daftar Kolom

| No | Nama Kolom | Tipe Data | Peran | Nilai / Rentang | Keterangan |
|---:|---|---|---|---|---|
| 1 | `id` | Integer | Identifier | Unik per pasien | Nomor identitas pasien (dihapus sebelum pemodelan) |
| 2 | `gender` | Kategorikal | Fitur | `Female` (2.994), `Male` (2.115), `Other` (1) | Jenis kelamin pasien |
| 3 | `age` | Numerik (Float) | Fitur | `0.08` – `82.0` (rata-rata `43.23`) | Usia pasien dalam tahun |
| 4 | `hypertension` | Biner (0/1) | Fitur | `0` (4.612), `1` (498) | `1` jika pasien memiliki riwayat hipertensi, `0` jika tidak |
| 5 | `heart_disease` | Biner (0/1) | Fitur | `0` (4.834), `1` (276) | `1` jika pasien memiliki penyakit jantung, `0` jika tidak |
| 6 | `ever_married` | Kategorikal | Fitur | `Yes` (3.353), `No` (1.757) | Status pernikahan pasien |
| 7 | `work_type` | Kategorikal | Fitur | `Private` (2.925), `Self-employed` (819), `children` (687), `Govt_job` (657), `Never_worked` (22) | Jenis pekerjaan pasien |
| 8 | `Residence_type` | Kategorikal | Fitur | `Urban` (2.596), `Rural` (2.514) | Tipe wilayah tempat tinggal |
| 9 | `avg_glucose_level` | Numerik (Float) | Fitur | `55.12` – `271.74` (rata-rata `106.15`) | Rata-rata kadar glukosa darah (mg/dL) |
| 10 | `bmi` | Numerik (Float) | Fitur | `10.3` – `97.6` (rata-rata `28.89`, `201` missing) | Indeks Massa Tubuh (*Body Mass Index*); nilai kosong diimputasi dengan median saat preprocessing |
| 11 | `smoking_status` | Kategorikal | Fitur | `never smoked` (1.892), `Unknown` (1.544), `formerly smoked` (885), `smokes` (789) | Riwayat merokok (`Unknown` menandakan informasi merokok tidak tersedia) |
| 12 | `stroke` | Biner (0/1) | **Target** | `0` (4.861 / 95,13%), `1` (249 / 4,87%) | `1` jika pasien mengalami stroke, `0` jika tidak (rasio ketidakseimbangan ~19,5:1) |

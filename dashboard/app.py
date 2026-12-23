
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# =====================================
# 1. KONFIGURASI DASHBOARD
# =====================================
st.set_page_config(
    page_title="Dashboard Deteksi Risiko Stroke",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).parent

def load_data(filename):
    path = BASE_DIR / filename
    if not path.exists():
        st.error(f"File tidak ditemukan: {filename}")
        st.stop()
    return pd.read_csv(path)

# =====================================
# 2. MEMUAT DATA
# =====================================
class_data = load_data("class_distribution.csv")
metrics = load_data("model_metrics.csv")
confusion = load_data("confusion_matrix.csv")
threshold = load_data("threshold_analysis.csv")

# =====================================
# 3. JUDUL DASHBOARD
# =====================================
st.title("🧠 Dashboard Deteksi Dini Risiko Stroke")
st.markdown(
    "Analisis performa Machine Learning dengan "
    "penanganan Imbalanced Data menggunakan Class Weight, "
    "SMOTE, dan SMOTENC."
)

st.divider()

# =====================================
# 4. RINGKASAN DATA
# =====================================
total = class_data["jumlah"].sum()
stroke = class_data.loc[
    class_data["stroke"] == 1, "jumlah"
].sum()
non_stroke = class_data.loc[
    class_data["stroke"] == 0, "jumlah"
].sum()

col1, col2, col3 = st.columns(3)

col1.metric("Total Pasien", f"{total:,}")
col2.metric("Kasus Stroke", f"{stroke:,}")
col3.metric("Bukan Stroke", f"{non_stroke:,}")

st.divider()

# =====================================
# 5. DISTRIBUSI KELAS
# =====================================
st.subheader("1. Distribusi Data Stroke")

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(
    ["Tidak Stroke", "Stroke"],
    [non_stroke, stroke]
)
ax.set_ylabel("Jumlah Pasien")
ax.set_title("Distribusi Kelas Target")
st.pyplot(fig)
plt.close(fig)

st.caption(
    f"Kasus stroke hanya {stroke / total * 100:.2f}% "
    "dari keseluruhan data. Hal ini menunjukkan "
    "adanya ketidakseimbangan kelas."
)

st.divider()

# =====================================
# 6. PERBANDINGAN MODEL
# =====================================
st.subheader("2. Perbandingan Performa 8 Model")

st.dataframe(metrics, use_container_width=True)

fig, ax = plt.subplots(figsize=(11, 5))
metrics.plot(
    x="Model",
    y=["Precision", "Recall", "F1-Score", "ROC-AUC"],
    kind="bar",
    ax=ax
)
ax.set_ylabel("Nilai")
ax.set_ylim(0, 1)
ax.set_title("Perbandingan Evaluasi Model")
ax.tick_params(axis="x", rotation=45)
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.divider()

# =====================================
# 7. CONFUSION MATRIX
# =====================================
st.subheader("3. Analisis Confusion Matrix")

selected_model = st.selectbox(
    "Pilih Model",
    confusion["Model"].tolist()
)

row = confusion[
    confusion["Model"] == selected_model
].iloc[0]

cm = [
    [row["TN"], row["FP"]],
    [row["FN"], row["TP"]]
]

fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Tidak Stroke", "Stroke"],
    yticklabels=["Tidak Stroke", "Stroke"],
    ax=ax
)
ax.set_xlabel("Prediksi")
ax.set_ylabel("Aktual")
ax.set_title(selected_model)
st.pyplot(fig)
plt.close(fig)

st.write(
    f"**True Negative:** {row['TN']} | "
    f"**False Positive:** {row['FP']} | "
    f"**False Negative:** {row['FN']} | "
    f"**True Positive:** {row['TP']}"
)

st.divider()

# =====================================
# 8. ANALISIS THRESHOLD
# =====================================
st.subheader("4. Analisis Threshold")

st.dataframe(threshold, use_container_width=True)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(
    threshold["Threshold"],
    threshold["Recall"],
    marker="o",
    label="Recall"
)
ax.plot(
    threshold["Threshold"],
    threshold["Precision"],
    marker="o",
    label="Precision"
)
ax.set_xlabel("Threshold")
ax.set_ylabel("Nilai")
ax.set_ylim(0, 1)
ax.set_title("Pengaruh Threshold terhadap Recall dan Precision")
ax.legend()
ax.grid(True)
st.pyplot(fig)
plt.close(fig)

st.divider()

# =====================================
# 9. KESIMPULAN
# =====================================
st.subheader("5. Kesimpulan dan Rekomendasi")

st.markdown("""
- Dataset memiliki ketidakseimbangan antara pasien stroke dan bukan stroke.
- Accuracy saja tidak cukup untuk mengevaluasi model.
- Recall penting untuk melihat kemampuan model menemukan pasien
  yang benar-benar mengalami stroke.
- False Negative perlu diperhatikan karena pasien berisiko
  dapat tidak terdeteksi.
- Pemilihan model harus mempertimbangkan keseimbangan
  antara Recall, Precision, F1-Score, dan ROC-AUC.
""")

st.info(
    "Catatan: Dashboard ini merupakan alat analisis akademik, "
    "bukan alat diagnosis medis."
)

st.caption("Mini Project Sains Data | Kelompok 5")

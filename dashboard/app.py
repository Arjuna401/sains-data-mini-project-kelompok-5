
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==================================================
# 1. KONFIGURASI DASHBOARD
# ==================================================
st.set_page_config(
    page_title="Dashboard Deteksi Risiko Stroke",
    page_icon="🧠",
    layout="wide"
)

BASE_DIR = Path(__file__).parent

def load_data(filename):
    file_path = BASE_DIR / filename

    if not file_path.exists():
        st.error(f"File tidak ditemukan: {filename}")
        st.stop()

    return pd.read_csv(file_path)


# ==================================================
# 2. MEMUAT DATA
# ==================================================
class_data = load_data("class_distribution.csv")
metrics = load_data("model_metrics.csv")
confusion = load_data("confusion_matrix.csv")
threshold = load_data("threshold_analysis.csv")
roc_data = load_data("roc_curves.csv")


# ==================================================
# 3. JUDUL DASHBOARD
# ==================================================
st.title("🧠 Dashboard Deteksi Dini Risiko Stroke")

st.markdown("""
Dashboard ini menyajikan analisis performa Machine Learning
dalam mendeteksi risiko stroke dengan penanganan
**Imbalanced Data** menggunakan:

- Class Weight
- SMOTE
- SMOTENC

Model yang dibandingkan adalah Logistic Regression
dan Random Forest.
""")

st.divider()


# ==================================================
# 4. RINGKASAN DATA
# ==================================================
st.header("Ringkasan Dataset")

total = int(class_data["jumlah"].sum())

stroke = int(
    class_data.loc[
        class_data["stroke"] == 1, "jumlah"
    ].sum()
)

non_stroke = int(
    class_data.loc[
        class_data["stroke"] == 0, "jumlah"
    ].sum()
)

stroke_percentage = stroke / total * 100

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Pasien", f"{total:,}")
col2.metric("Kasus Stroke", f"{stroke:,}")
col3.metric("Bukan Stroke", f"{non_stroke:,}")
col4.metric("Persentase Stroke", f"{stroke_percentage:.2f}%")

st.caption(
    "Dataset menunjukkan bahwa jumlah pasien yang mengalami "
    "stroke jauh lebih sedikit dibandingkan pasien yang tidak mengalami stroke."
)

st.divider()


# ==================================================
# 5. DISTRIBUSI KELAS
# ==================================================
st.header("1. Distribusi Data Stroke")

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.bar(
        ["Tidak Stroke", "Stroke"],
        [non_stroke, stroke]
    )

    ax.set_ylabel("Jumlah Pasien")
    ax.set_title("Distribusi Kelas Target")

    st.pyplot(fig)
    plt.close(fig)

with col2:
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.pie(
        [non_stroke, stroke],
        labels=["Tidak Stroke", "Stroke"],
        autopct="%1.2f%%",
        startangle=90
    )

    ax.set_title("Proporsi Pasien Stroke")

    st.pyplot(fig)
    plt.close(fig)

st.info(
    f"Hanya {stroke_percentage:.2f}% data merupakan kasus stroke. "
    "Kondisi ini menunjukkan adanya ketidakseimbangan kelas "
    "(imbalanced data)."
)

st.divider()


# ==================================================
# 6. PERBANDINGAN PERFORMA 8 MODEL
# ==================================================
st.header("2. Perbandingan Performa 8 Model")

st.dataframe(
    metrics.style.format({
        "Accuracy": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
        "F1-Score": "{:.4f}",
        "ROC-AUC": "{:.4f}"
    }),
    use_container_width=True
)

fig, ax = plt.subplots(figsize=(13, 6))

metrics.plot(
    x="Model",
    y=["Precision", "Recall", "F1-Score", "ROC-AUC"],
    kind="bar",
    ax=ax
)

ax.set_ylabel("Nilai Evaluasi")
ax.set_xlabel("Model")
ax.set_ylim(0, 1)
ax.set_title("Perbandingan Metrik Evaluasi Model")
ax.tick_params(axis="x", rotation=40)

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.caption(
    "Recall menunjukkan kemampuan model menemukan pasien "
    "yang benar-benar mengalami stroke."
)

st.divider()


# ==================================================
# 7. ROC CURVE
# ==================================================
st.header("3. ROC Curve - Perbandingan 8 Model")

fig, ax = plt.subplots(figsize=(10, 7))

for model_name, group in roc_data.groupby("Model"):

    group = group.sort_values("FPR")

    auc_value = metrics.loc[
        metrics["Model"] == model_name,
        "ROC-AUC"
    ]

    label = model_name

    if not auc_value.empty:
        label += f" (AUC = {auc_value.iloc[0]:.3f})"

    ax.plot(
        group["FPR"],
        group["TPR"],
        label=label
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve - Perbandingan Model")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend(fontsize=8, loc="lower right")
ax.grid(True, alpha=0.3)

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.caption(
    "Semakin mendekati sudut kiri atas, semakin baik kemampuan "
    "model membedakan kelas stroke dan tidak stroke."
)

st.divider()


# ==================================================
# 8. CONFUSION MATRIX
# ==================================================
st.header("4. Analisis Confusion Matrix")

selected_model = st.selectbox(
    "Pilih Model untuk dianalisis:",
    confusion["Model"].tolist()
)

row = confusion[
    confusion["Model"] == selected_model
].iloc[0]

tn = int(row["TN"])
fp = int(row["FP"])
fn = int(row["FN"])
tp = int(row["TP"])

cm = [
    [tn, fp],
    [fn, tp]
]

fig, ax = plt.subplots(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Tidak Stroke", "Stroke"],
    yticklabels=["Tidak Stroke", "Stroke"],
    ax=ax
)

ax.set_xlabel("Prediksi Model")
ax.set_ylabel("Kondisi Aktual")
ax.set_title(f"Confusion Matrix - {selected_model}")

st.pyplot(fig)
plt.close(fig)

col1, col2, col3, col4 = st.columns(4)

col1.metric("True Negative", tn)
col2.metric("False Positive", fp)
col3.metric("False Negative", fn)
col4.metric("True Positive", tp)

st.markdown("""
**Interpretasi:**

- **True Negative (TN):** Pasien tidak stroke dan diprediksi tidak stroke.
- **False Positive (FP):** Pasien tidak stroke tetapi diprediksi stroke.
- **False Negative (FN):** Pasien stroke tetapi diprediksi tidak stroke.
- **True Positive (TP):** Pasien stroke dan berhasil diprediksi stroke.
""")

st.warning(
    f"Model {selected_model} menghasilkan {fn} False Negative. "
    "Artinya, terdapat pasien stroke yang tidak berhasil dikenali model."
)

st.divider()


# ==================================================
# 9. ANALISIS THRESHOLD
# ==================================================
st.header("5. Analisis Threshold")

st.dataframe(
    threshold.style.format({
        "Threshold": "{:.2f}",
        "Recall": "{:.4f}",
        "Precision": "{:.4f}"
    }),
    use_container_width=True
)

fig, ax = plt.subplots(figsize=(10, 5))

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
ax.grid(True, alpha=0.3)

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.info(
    "Threshold yang lebih rendah dapat meningkatkan Recall, "
    "tetapi biasanya juga meningkatkan False Positive. "
    "Pemilihannya perlu mempertimbangkan dampak kesalahan prediksi."
)

st.divider()


# ==================================================
# 10. SIMULASI ANALISIS BIAYA RISIKO (FN VS FP)
# ==================================================
st.header("6. Simulasi Analisis Biaya Risiko (FN vs FP)")

st.markdown(
    "Pada deteksi dini stroke, kesalahan **False Negative (FN)** "
    "(pasien stroke tidak terdeteksi) memiliki konsekuensi jauh lebih berat "
    "dibandingkan **False Positive (FP)** (pemeriksaan lanjutan tambahan). "
    "Simulasi berikut menggunakan bobot relatif untuk membandingkan total "
    "biaya kesalahan antarmodel."
)

rasio_fn = st.select_slider(
    "Pilih Rasio Biaya Relatif (FN : FP):",
    options=[1, 5, 10, 20],
    value=10,
    format_func=lambda x: f"{x} : 1"
)

cost_df = confusion.copy()
cost_df["Biaya_FN"] = cost_df["FN"] * rasio_fn
cost_df["Biaya_FP"] = cost_df["FP"] * 1
cost_df["Total_Biaya_Relatif"] = cost_df["Biaya_FN"] + cost_df["Biaya_FP"]
cost_df_sorted = cost_df.sort_values("Total_Biaya_Relatif")

st.dataframe(
    cost_df_sorted[["Model", "FN", "FP", "Biaya_FN", "Biaya_FP", "Total_Biaya_Relatif"]],
    use_container_width=True
)

fig, ax = plt.subplots(figsize=(11, 5))
ax.barh(
    cost_df_sorted["Model"],
    cost_df_sorted["Total_Biaya_Relatif"],
    color="#2b8cbe"
)
ax.set_xlabel(f"Total Biaya Relatif (Rasio FN:FP = {rasio_fn}:1)")
ax.set_title(f"Perbandingan Total Biaya Risiko Kesalahan (Rasio {rasio_fn}:1)")
ax.invert_yaxis()
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

best_cost_model = cost_df_sorted.iloc[0]["Model"]
best_cost_val = int(cost_df_sorted.iloc[0]["Total_Biaya_Relatif"])
st.success(
    f"Pada rasio biaya FN:FP = {rasio_fn}:1, model dengan total biaya relatif "
    f"terendah adalah **{best_cost_model}** ({best_cost_val} unit biaya relatif)."
)

st.divider()


# ==================================================
# 11. KESIMPULAN DAN REKOMENDASI
# ==================================================
st.header("7. Kesimpulan dan Rekomendasi")

st.markdown("""
### Kesimpulan

1. Dataset memiliki ketidakseimbangan kelas antara pasien stroke
   dan pasien yang tidak mengalami stroke.
2. Accuracy saja tidak cukup untuk mengevaluasi model pada
   dataset yang tidak seimbang.
3. Class Weight, SMOTE, dan SMOTENC dapat membantu meningkatkan
   kemampuan model mengenali kelas minoritas.
4. Recall menjadi metrik penting karena berkaitan dengan
   kemampuan mendeteksi pasien stroke.
5. False Negative perlu diperhatikan karena pasien yang
   sebenarnya mengalami stroke dapat tidak terdeteksi.

### Rekomendasi

1. Mempertimbangkan model dengan Recall yang baik untuk
   mengurangi kasus stroke yang tidak terdeteksi.
2. Memperhatikan Precision agar jumlah peringatan positif palsu
   tidak terlalu tinggi.
3. Menggunakan Confusion Matrix untuk memahami dampak
   kesalahan prediksi.
4. Melakukan pengujian lebih lanjut sebelum model digunakan
   dalam lingkungan pelayanan kesehatan.
""")

st.warning(
    "Catatan: Dashboard ini merupakan alat analisis akademik "
    "dan bukan alat diagnosis atau pengganti pemeriksaan medis."
)

st.divider()

# ==================================================
# 11. FOOTER
# ==================================================
st.caption(
    "Mini Project Sains Data | Pertemuan 15 | Kelompok 5 "
    "| Universitas Mercu Buana"
)

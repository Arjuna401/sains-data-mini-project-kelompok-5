import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ==================================================
# 1. KONFIGURASI HALAMAN
# ==================================================
st.set_page_config(
    page_title="Dashboard Analisis & Prediksi Risiko Stroke — Kelompok 5",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR.parent
DATASET_PATH = REPO_DIR / "data" / "healthcare-dataset-stroke-data.csv"

NUMERICAL_FEATURES = [
    "age",
    "hypertension",
    "heart_disease",
    "avg_glucose_level",
    "bmi",
]
CATEGORICAL_FEATURES = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]
CORE_8_MODELS = [
    "LR - Baseline",
    "LR - Class Weight",
    "LR - SMOTE",
    "RF - Baseline",
    "RF - Class Weight",
    "RF - SMOTE",
    "LR - SMOTENC",
    "RF - SMOTENC",
]


# ==================================================
# 2. DATA LOADING & LIVE LOCAL MODEL TRAINING
# ==================================================
@st.cache_data(show_spinner="Memuat dataset stroke...")
def load_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        st.error(f"Dataset tidak ditemukan di: {DATASET_PATH}")
        st.stop()
    return pd.read_csv(DATASET_PATH)


@st.cache_resource(show_spinner="Melatih 10 model Machine Learning secara lokal (hanya sekali)...")
def train_all_models():
    df = load_dataset()
    X = df.drop(columns=["id", "stroke"])
    y = df["stroke"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SklearnPipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERICAL_FEATURES,
            ),
            (
                "cat",
                SklearnPipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    preprocessor_smotenc = ColumnTransformer(
        transformers=[
            (
                "num",
                SklearnPipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERICAL_FEATURES,
            ),
            (
                "cat",
                SklearnPipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    cat_indices = list(
        range(
            len(NUMERICAL_FEATURES),
            len(NUMERICAL_FEATURES) + len(CATEGORICAL_FEATURES),
        )
    )

    model_defs = {
        "LR - Baseline": SklearnPipeline(
            [("preprocessor", preprocessor), ("model", LogisticRegression(max_iter=1000))]
        ),
        "LR - Class Weight": SklearnPipeline(
            [
                ("preprocessor", preprocessor),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "LR - SMOTE": ImbPipeline(
            [
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=42)),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "RF - Baseline": SklearnPipeline(
            [
                ("preprocessor", preprocessor),
                ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
            ]
        ),
        "RF - Class Weight": SklearnPipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1
                    ),
                ),
            ]
        ),
        "RF - SMOTE": ImbPipeline(
            [
                ("preprocessor", preprocessor),
                ("smote", SMOTE(random_state=42)),
                ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
            ]
        ),
        "LR - SMOTENC": ImbPipeline(
            [
                ("preprocessor", preprocessor_smotenc),
                ("smotenc", SMOTENC(categorical_features=cat_indices, random_state=42)),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "RF - SMOTENC": ImbPipeline(
            [
                ("preprocessor", preprocessor_smotenc),
                ("smotenc", SMOTENC(categorical_features=cat_indices, random_state=42)),
                ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
            ]
        ),
        "DT - Baseline": SklearnPipeline(
            [
                ("preprocessor", preprocessor),
                ("model", DecisionTreeClassifier(random_state=42)),
            ]
        ),
        "DT - Class Weight": SklearnPipeline(
            [
                ("preprocessor", preprocessor),
                ("model", DecisionTreeClassifier(random_state=42, class_weight="balanced")),
            ]
        ),
    }

    fitted_models = {}
    metrics_rows = []
    cm_rows = []
    roc_store = {}
    prob_store = {}

    for name, pipe in model_defs.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        fitted_models[name] = pipe
        prob_store[name] = y_prob
        roc_store[name] = (fpr, tpr)

        metrics_rows.append(
            {
                "Model": name,
                "Kategori": "8 Model Utama" if name in CORE_8_MODELS else "Pembanding Decision Tree",
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred, zero_division=0),
                "F1-Score": f1_score(y_test, y_pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, y_prob),
                "TP": int(tp),
                "FN": int(fn),
                "FP": int(fp),
                "TN": int(tn),
            }
        )
        cm_rows.append({"Model": name, "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)})

    return {
        "df": df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "models": fitted_models,
        "metrics_df": pd.DataFrame(metrics_rows),
        "cm_df": pd.DataFrame(cm_rows),
        "roc_store": roc_store,
        "prob_store": prob_store,
    }


bundle = train_all_models()
df = bundle["df"]
X_test = bundle["X_test"]
y_test = bundle["y_test"]
metrics_df = bundle["metrics_df"]
cm_df = bundle["cm_df"]
roc_store = bundle["roc_store"]
prob_store = bundle["prob_store"]
fitted_models = bundle["models"]


# ==================================================
# 3. SIDEBAR NAVIGASI
# ==================================================
with st.sidebar:
    st.title("🧠 Stroke Risk Analytics")
    st.caption("Program Analisis & Dashboard Web Lokal — Kelompok 5 (UMB)")
    st.divider()

    menu = st.radio(
        "Navigasi Modul:",
        [
            "1. Ringkasan & EDA Interaktif",
            "2. Komparasi Model & ROC Curve",
            "3. Confusion Matrix & Threshold Live",
            "4. Simulasi Biaya Risiko (FN vs FP)",
            "5. Error Analysis Explorer (M2)",
            "6. Simulasi Prediksi Pasien (Demo)",
            "7. Kesimpulan, Rekomendasi & Tim",
        ],
    )

    st.divider()
    include_dt = st.checkbox("Sertakan Pembanding Decision Tree (10 Model)", value=True)
    st.caption(
        "Berjalan 100% lokal (tanpa Google Colab) dengan split data 80:20 "
        "`random_state=42` yang identik dengan notebook."
    )

active_models = (
    metrics_df["Model"].tolist()
    if include_dt
    else [m for m in metrics_df["Model"].tolist() if m in CORE_8_MODELS]
)
active_metrics = metrics_df[metrics_df["Model"].isin(active_models)].reset_index(drop=True)
active_cm = cm_df[cm_df["Model"].isin(active_models)].reset_index(drop=True)


# ==================================================
# HALAMAN 1: RINGKASAN & EDA INTERAKTIF
# ==================================================
if menu == "1. Ringkasan & EDA Interaktif":
    st.title("🧠 Dashboard Deteksi Dini Risiko Stroke (Web Lokal)")
    st.markdown(
        "Aplikasi analisis *end-to-end* untuk membandingkan strategi penanganan **Imbalanced Data** "
        "(**Baseline**, **Class Weight**, **SMOTE**, **SMOTENC**) pada **Logistic Regression**, "
        "**Random Forest**, dan **Decision Tree**."
    )

    total = len(df)
    stroke_cnt = int((df["stroke"] == 1).sum())
    non_stroke_cnt = int((df["stroke"] == 0).sum())
    stroke_pct = stroke_cnt / total * 100
    missing_bmi = int(df["bmi"].isna().sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Pasien", f"{total:,}")
    c2.metric("Kasus Stroke (1)", f"{stroke_cnt:,}", f"{stroke_pct:.2f}%")
    c3.metric("Tidak Stroke (0)", f"{non_stroke_cnt:,}", f"{100 - stroke_pct:.2f}%")
    c4.metric("Rasio Imbalance", f"{non_stroke_cnt / stroke_cnt:.1f} : 1")
    c5.metric("Missing Value (BMI)", f"{missing_bmi}", f"{missing_bmi / total * 100:.2f}%")

    st.divider()
    st.subheader("Distribusi Kelas Target & Jebakan Accuracy")
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        bars = ax.bar(
            ["Tidak Stroke (0)", "Stroke (1)"],
            [non_stroke_cnt, stroke_cnt],
            color=["#3b82f6", "#ef4444"],
        )
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{int(h):,}",
                (b.get_x() + b.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        ax.set_ylabel("Jumlah Pasien")
        ax.set_title("Distribusi Kelas Target")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.pie(
            [non_stroke_cnt, stroke_cnt],
            labels=["Tidak Stroke (95,13%)", "Stroke (4,87%)"],
            autopct="%1.2f%%",
            startangle=90,
            colors=["#3b82f6", "#ef4444"],
            explode=(0, 0.08),
        )
        ax.set_title("Proporsi Ketidakseimbangan Kelas")
        st.pyplot(fig)
        plt.close(fig)

    st.info(
        "Karena 95,13% data adalah kelas negatif, model naif yang menebak semua pasien 'Tidak Stroke' "
        "tetap meraih Accuracy 95,13% tetapi Recall 0%. Inilah alasan evaluasi wajib memakai Recall, "
        "Precision, F1-Score, ROC-AUC, dan analisis biaya FN vs FP."
    )

    st.divider()
    st.subheader("Eksplorasi Fitur Interaktif (Live EDA)")
    f1, f2, f3 = st.columns(3)
    with f1:
        sel_gender = st.multiselect(
            "Filter Gender:",
            options=sorted(df["gender"].unique().tolist()),
            default=sorted(df["gender"].unique().tolist()),
        )
    with f2:
        sel_smoking = st.multiselect(
            "Filter Status Merokok:",
            options=sorted(df["smoking_status"].unique().tolist()),
            default=sorted(df["smoking_status"].unique().tolist()),
        )
    with f3:
        age_range = st.slider(
            "Rentang Usia (tahun):",
            float(df["age"].min()),
            float(df["age"].max()),
            (0.0, 82.0),
        )

    filtered_df = df[
        df["gender"].isin(sel_gender)
        & df["smoking_status"].isin(sel_smoking)
        & df["age"].between(age_range[0], age_range[1])
    ]
    st.caption(
        f"Menampilkan **{len(filtered_df):,}** pasien "
        f"(**{int(filtered_df['stroke'].sum())}** kasus stroke | "
        f"tingkat stroke **{filtered_df['stroke'].mean() * 100:.2f}%**)."
        if len(filtered_df) > 0
        else "Tidak ada data sesuai filter."
    )

    if len(filtered_df) > 0:
        e1, e2 = st.columns(2)
        with e1:
            fig, ax = plt.subplots(figsize=(6.5, 4))
            sns.boxplot(data=filtered_df, x="stroke", y="age", palette=["#3b82f6", "#ef4444"], ax=ax)
            ax.set_xticklabels(["Tidak Stroke (0)", "Stroke (1)"])
            ax.set_title("Distribusi Usia Berdasarkan Status Stroke")
            st.pyplot(fig)
            plt.close(fig)

        with e2:
            fig, ax = plt.subplots(figsize=(6.5, 4))
            corr = filtered_df[NUMERICAL_FEATURES + ["stroke"]].corr()
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
            ax.set_title("Matriks Korelasi Fitur Numerik & Target")
            st.pyplot(fig)
            plt.close(fig)

        with st.expander("Lihat Pratinjau Dataset & Statistik Deskriptif"):
            st.dataframe(filtered_df.head(20), width="stretch")
            st.dataframe(filtered_df[NUMERICAL_FEATURES].describe().round(2), width="stretch")


# ==================================================
# HALAMAN 2: KOMPARASI MODEL & ROC CURVE
# ==================================================
elif menu == "2. Komparasi Model & ROC Curve":
    st.title("🤖 Perbandingan Performa Model & Kurva ROC")
    st.markdown(
        f"Evaluasi dilakukan pada **1.022 data uji** (20% *stratified split*, **50 kasus stroke aktual**). "
        f"Saat ini menampilkan **{len(active_models)} model**."
    )

    st.dataframe(
        active_metrics.style.format(
            {
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}",
                "ROC-AUC": "{:.4f}",
            }
        ).highlight_max(subset=["Recall", "F1-Score", "ROC-AUC"], color="#1e4620"),
        width="stretch",
        hide_index=True,
    )

    best_f1_row = active_metrics.loc[active_metrics["F1-Score"].idxmax()]
    best_auc_row = active_metrics.loc[active_metrics["ROC-AUC"].idxmax()]
    best_rec_row = active_metrics.loc[active_metrics["Recall"].idxmax()]

    k1, k2, k3 = st.columns(3)
    k1.metric("Recall Tertinggi", f"{best_rec_row['Recall']:.2%}", best_rec_row["Model"])
    k2.metric("F1-Score Tertinggi", f"{best_f1_row['F1-Score']:.4f}", best_f1_row["Model"])
    k3.metric("ROC-AUC Tertinggi", f"{best_auc_row['ROC-AUC']:.4f}", best_auc_row["Model"])

    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Grafik Perbandingan Metrik")
        fig, ax = plt.subplots(figsize=(8, 5.5))
        active_metrics.plot(
            x="Model",
            y=["Precision", "Recall", "F1-Score", "ROC-AUC"],
            kind="bar",
            ax=ax,
        )
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Skor")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=40)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("ROC Curve — Perbandingan Model")
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for m in active_models:
            fpr, tpr = roc_store[m]
            auc_val = active_metrics.loc[active_metrics["Model"] == m, "ROC-AUC"].iloc[0]
            ax.plot(fpr, tpr, label=f"{m} (AUC = {auc_val:.4f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier (0.50)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.set_title("Kurva ROC pada Data Uji")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ==================================================
# HALAMAN 3: CONFUSION MATRIX & THRESHOLD LIVE
# ==================================================
elif menu == "3. Confusion Matrix & Threshold Live":
    st.title("🎯 Analisis Confusion Matrix & Simulasi Threshold Live")

    c_sel, c_thr = st.columns([2, 2])
    with c_sel:
        selected_model = st.selectbox(
            "Pilih Model:",
            options=active_models,
            index=active_models.index("LR - SMOTENC") if "LR - SMOTENC" in active_models else 0,
        )
    with c_thr:
        threshold_val = st.slider(
            "Ambang Batas Probabilitas (Threshold):",
            min_value=0.05,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )

    y_prob = prob_store[selected_model]
    y_pred_thr = (y_prob >= threshold_val).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_thr).ravel()
    rec = recall_score(y_test, y_pred_thr, zero_division=0)
    prec = precision_score(y_test, y_pred_thr, zero_division=0)
    f1 = f1_score(y_test, y_pred_thr, zero_division=0)
    acc = accuracy_score(y_test, y_pred_thr)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("True Positive (TP)", int(tp), "Stroke Terdeteksi")
    m2.metric("False Negative (FN)", int(fn), "Kecolongan!", delta_color="inverse")
    m3.metric("False Positive (FP)", int(fp), "Alarm Palsu", delta_color="off")
    m4.metric("True Negative (TN)", int(tn), "Aman Benar")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Recall", f"{rec:.4f}")
    s2.metric("Precision", f"{prec:.4f}")
    s3.metric("F1-Score", f"{f1:.4f}")
    s4.metric("Accuracy", f"{acc:.4f}")

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4.8))
        sns.heatmap(
            [[tn, fp], [fn, tp]],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Pred: Tidak Stroke", "Pred: Stroke"],
            yticklabels=["Aktual: Tidak Stroke", "Aktual: Stroke"],
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix — {selected_model} (Threshold = {threshold_val:.2f})")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        thr_grid = np.round(np.arange(0.10, 0.91, 0.05), 2)
        thr_rows = []
        for t in thr_grid:
            p_t = (y_prob >= t).astype(int)
            tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_test, p_t).ravel()
            thr_rows.append(
                {
                    "Threshold": t,
                    "Recall": recall_score(y_test, p_t, zero_division=0),
                    "Precision": precision_score(y_test, p_t, zero_division=0),
                    "F1-Score": f1_score(y_test, p_t, zero_division=0),
                    "FN": int(fn_t),
                    "FP": int(fp_t),
                }
            )
        thr_df = pd.DataFrame(thr_rows)

        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        ax.plot(thr_df["Threshold"], thr_df["Recall"], marker="o", label="Recall")
        ax.plot(thr_df["Threshold"], thr_df["Precision"], marker="s", label="Precision")
        ax.plot(thr_df["Threshold"], thr_df["F1-Score"], marker="^", label="F1-Score")
        ax.axvline(threshold_val, color="red", linestyle="--", label=f"Threshold Aktif ({threshold_val:.2f})")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Nilai Metrik")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Trade-off Threshold — {selected_model}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    st.warning(
        f"Pada threshold **{threshold_val:.2f}**, model **{selected_model}** mendeteksi **{tp} dari 50** "
        f"kasus stroke (Recall **{rec:.1%}**), melewatkan **{fn}** pasien stroke (FN), dan memicu "
        f"**{fp}** pemeriksaan lanjutan berlebih (FP)."
    )


# ==================================================
# HALAMAN 4: SIMULASI BIAYA RISIKO (FN VS FP)
# ==================================================
elif menu == "4. Simulasi Biaya Risiko (FN vs FP)":
    st.title("💰 Simulasi Analisis Biaya Risiko Kesalahan (FN vs FP)")
    st.markdown(
        "Kesalahan **False Negative (FN)** berarti pasien stroke gagal terdeteksi sejak dini, "
        "sedangkan **False Positive (FP)** berarti pasien sehat menjalani pemeriksaan lanjutan tambahan. "
        "Atur rasio bobot biaya relatif di bawah ini untuk melihat model paling efisien."
    )

    c1, c2 = st.columns([1, 2])
    with c1:
        preset = st.radio("Preset Rasio FN : FP", [1, 5, 10, 20], index=2, format_func=lambda x: f"{x} : 1")
    with c2:
        rasio_fn = st.slider(
            "Atau geser rasio biaya FN relatif terhadap FP (1 unit FP):",
            min_value=1,
            max_value=40,
            value=preset,
        )

    cost_df = active_cm.copy()
    cost_df["Biaya_FN"] = cost_df["FN"] * rasio_fn
    cost_df["Biaya_FP"] = cost_df["FP"] * 1
    cost_df["Total_Biaya_Relatif"] = cost_df["Biaya_FN"] + cost_df["Biaya_FP"]
    cost_df_sorted = cost_df.sort_values("Total_Biaya_Relatif").reset_index(drop=True)

    best_row = cost_df_sorted.iloc[0]
    st.success(
        f"Pada rasio **FN:FP = {rasio_fn}:1**, model dengan total biaya risiko terendah adalah "
        f"**{best_row['Model']}** (**{int(best_row['Total_Biaya_Relatif'])}** unit biaya relatif | "
        f"FN={int(best_row['FN'])}, FP={int(best_row['FP'])})."
    )

    col1, col2 = st.columns([1.2, 1.3])
    with col1:
        st.dataframe(
            cost_df_sorted[["Model", "FN", "FP", "Biaya_FN", "Biaya_FP", "Total_Biaya_Relatif"]],
            width="stretch",
            hide_index=True,
        )
    with col2:
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ["#16a34a" if i == 0 else "#2b8cbe" for i in range(len(cost_df_sorted))]
        ax.barh(cost_df_sorted["Model"], cost_df_sorted["Total_Biaya_Relatif"], color=colors)
        ax.set_xlabel(f"Total Biaya Relatif (Rasio FN:FP = {rasio_fn}:1)")
        ax.set_title("Peringkat Total Biaya Risiko Kesalahan Antar-Model")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


# ==================================================
# HALAMAN 5: ERROR ANALYSIS EXPLORER (M2)
# ==================================================
elif menu == "5. Error Analysis Explorer (M2)":
    st.title("🔍 Error Analysis Explorer — Kasus Salah Prediksi (M2)")
    st.markdown(
        "Inspeksi langsung baris data uji yang salah diprediksi (**False Negative** maupun **False Positive**) "
        "lengkap dengan fitur asli pasien dan probabilitas prediksi model."
    )

    h1, h2 = st.columns(2)
    with h1:
        st.info(
            "**Studi Kasus M2 — Arjuna Putra R. P. (`41525010139`)**\n\n"
            "- **Model:** `LR - SMOTE` | **Indeks Uji:** `#133` (**False Negative**)\n"
            "- **Probabilitas Stroke:** `0,1364` (Aktual `1`, Prediksi `0`)\n"
            "- **Profil:** Female, 38 thn, hipertensi `0`, jantung `0`, glukosa `101,45`, BMI kosong (imputasi median), `formerly smoked`."
        )
    with h2:
        st.warning(
            "**Studi Kasus M2 — Bayu Samudra B (`41525010020`)**\n\n"
            "- **Model:** `LR - SMOTENC` (`0,1857`) & `RF - SMOTENC` (`0,0550`) | **Indeks Uji:** `#94` / ID `54385` (**False Negative**)\n"
            "- **Profil:** Male, 45 thn, hipertensi `0`, jantung `0`, glukosa `64,14`, BMI `29,4` (tanpa missing), `never smoked`."
        )

    c1, c2 = st.columns(2)
    with c1:
        err_model = st.selectbox(
            "Pilih Model untuk Error Analysis:",
            options=active_models,
            index=active_models.index("LR - SMOTENC") if "LR - SMOTENC" in active_models else 0,
        )
    with c2:
        err_type_filter = st.radio(
            "Jenis Kesalahan:",
            ["False Negative (FN)", "False Positive (FP)", "Semua Kesalahan"],
            horizontal=True,
        )

    y_prob = prob_store[err_model]
    y_pred = (y_prob >= 0.5).astype(int)

    err_df = X_test.copy()
    err_df.insert(0, "index_data", X_test.index)
    err_df.insert(1, "patient_id", df.loc[X_test.index, "id"].values)
    err_df["aktual"] = y_test.values
    err_df["prediksi"] = y_pred
    err_df["prob_stroke"] = np.round(y_prob, 4)
    err_df["tipe_error"] = np.where(
        (err_df["aktual"] == 1) & (err_df["prediksi"] == 0),
        "False Negative (FN)",
        np.where(
            (err_df["aktual"] == 0) & (err_df["prediksi"] == 1),
            "False Positive (FP)",
            "Benar",
        ),
    )

    if err_type_filter == "Semua Kesalahan":
        view_df = err_df[err_df["tipe_error"] != "Benar"]
    else:
        view_df = err_df[err_df["tipe_error"] == err_type_filter]

    st.metric(f"Jumlah Kasus ({err_type_filter}) pada {err_model}", len(view_df))
    st.dataframe(view_df.reset_index(drop=True), width="stretch", height=320)

    if len(view_df) > 0:
        st.divider()
        st.subheader("Bedah Detail 1 Kasus Pasien")
        chosen_idx = st.selectbox(
            "Pilih Indeks Data Uji untuk Dibedah:",
            options=view_df["index_data"].tolist(),
        )
        row = view_df[view_df["index_data"] == chosen_idx].iloc[0]

        avg_stroke_age = df.loc[df["stroke"] == 1, "age"].mean()
        avg_stroke_gluc = df.loc[df["stroke"] == 1, "avg_glucose_level"].mean()

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Indeks / Patient ID", f"#{int(row['index_data'])} / {int(row['patient_id'])}")
        d2.metric("Aktual vs Prediksi", f"{int(row['aktual'])} vs {int(row['prediksi'])}")
        d3.metric("Probabilitas Stroke", f"{row['prob_stroke']:.4f}")
        d4.metric("Tipe Error", row["tipe_error"])

        st.markdown(
            f"- **Profil Pasien:** {row['gender']}, usia **{row['age']} tahun** (rata-rata pasien stroke di dataset: **{avg_stroke_age:.1f} tahun**), "
            f"hipertensi = `{row['hypertension']}`, penyakit jantung = `{row['heart_disease']}`, "
            f"glukosa = **{row['avg_glucose_level']:.2f} mg/dL** (rata-rata pasien stroke: **{avg_stroke_gluc:.1f} mg/dL**), "
            f"BMI = `{'Kosong (NaN)' if pd.isna(row['bmi']) else row['bmi']}`, "
            f"pekerjaan = `{row['work_type']}`, wilayah = `{row['Residence_type']}`, merokok = `{row['smoking_status']}`."
        )


# ==================================================
# HALAMAN 6: SIMULASI PREDIKSI PASIEN (LIVE DEMO)
# ==================================================
elif menu == "6. Simulasi Prediksi Pasien (Demo)":
    st.title("🩺 Simulasi Prediksi Risiko Stroke Pasien (Live Demo)")
    st.markdown(
        "Masukkan profil pasien di bawah ini untuk menjalankan inferensi *real-time* secara lokal "
        "menggunakan model yang telah dilatih."
    )

    with st.form("patient_sim_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            sim_model = st.selectbox(
                "Model Prediksi:",
                ["LR - SMOTENC", "LR - SMOTE", "RF - SMOTENC", "DT - Class Weight", "LR - Class Weight"],
            )
            gender = st.selectbox("Jenis Kelamin", ["Female", "Male", "Other"])
            age = st.slider("Usia (tahun)", 1.0, 85.0, 58.0, 1.0)
            ever_married = st.selectbox("Pernah Menikah?", ["Yes", "No"])
        with col2:
            hypertension = st.selectbox("Riwayat Hipertensi", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            heart_disease = st.selectbox("Riwayat Penyakit Jantung", [0, 1], format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)")
            avg_glucose_level = st.number_input("Rata-rata Kadar Glukosa (mg/dL)", 50.0, 300.0, 145.0, step=1.0)
            bmi = st.number_input("BMI (Body Mass Index)", 10.0, 65.0, 29.5, step=0.5)
        with col3:
            work_type = st.selectbox(
                "Jenis Pekerjaan",
                ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
            )
            residence_type = st.selectbox("Wilayah Tempat Tinggal", ["Urban", "Rural"])
            smoking_status = st.selectbox(
                "Status Merokok",
                ["never smoked", "formerly smoked", "smokes", "Unknown"],
            )
            sim_threshold = st.slider("Threshold Keputusan", 0.10, 0.80, 0.50, 0.05)

        submitted = st.form_submit_button("🔍 Hitung Risiko Stroke", width="stretch")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "age": age,
                    "hypertension": hypertension,
                    "heart_disease": heart_disease,
                    "ever_married": ever_married,
                    "work_type": work_type,
                    "Residence_type": residence_type,
                    "avg_glucose_level": avg_glucose_level,
                    "bmi": bmi,
                    "smoking_status": smoking_status,
                }
            ]
        )
        pipe = fitted_models[sim_model]
        prob = float(pipe.predict_proba(input_df)[0, 1])
        pred_label = 1 if prob >= sim_threshold else 0

        r1, r2, r3 = st.columns(3)
        r1.metric("Probabilitas Risiko Stroke", f"{prob:.2%}")
        r2.metric(
            "Status Skrining",
            "BERISIKO TINGGI (1)" if pred_label == 1 else "RISIKO RENDAH (0)",
        )
        r3.metric("Model & Threshold", f"{sim_model} (≥ {sim_threshold:.2f})")

        st.progress(min(max(prob, 0.0), 1.0))

        if pred_label == 1:
            st.error(
                "**Rekomendasi Skrining:** Pasien ditandai berisiko stroke oleh model. "
                "Disarankan untuk segera menjalani pemeriksaan klinis lanjutan oleh tenaga medis."
            )
        else:
            st.success(
                "**Rekomendasi Skrining:** Pasien berada di bawah ambang risiko saat ini. "
                "Tetap jaga pola hidup sehat dan pemeriksaan rutin."
            )

    st.warning(
        "**Disclaimer Akademik:** Simulasi ini merupakan eksperimen mata kuliah Sains Data (UMB) "
        "dan **bukan** alat diagnosis medis maupun pengganti pemeriksaan dokter."
    )


# ==================================================
# HALAMAN 7: KESIMPULAN, REKOMENDASI & TIM
# ==================================================
else:
    st.title("📋 Kesimpulan, Rekomendasi & Tim Kelompok 5")

    st.markdown(
        """
### Kesimpulan Utama
1. **Ketidakseimbangan Kelas Ekstrem:** Dari 5.110 pasien, hanya **249 (4,87%)** yang mengalami stroke (rasio ~19,5:1).
2. **Jebakan Accuracy:** `LR - Baseline` meraih Accuracy **95,21%**, tetapi Recall hanya **2%** (49 dari 50 kasus stroke lolos / *False Negative*).
3. **Efektivitas Penanganan Imbalanced Data:** `LR - SMOTENC` dan `LR - SMOTE` menaikkan Recall dari **0,02 menjadi 0,80** (mendeteksi 40 dari 50 pasien stroke; FN turun dari 49 menjadi 10).
4. **Pembanding Decision Tree:** Eksperimen tambahan `DT - Baseline` dan `DT - Class Weight` melengkapi perbandingan sesuai soal Kelompok 5 (`Logistic Regression vs Decision Tree / Random Forest`) sekaligus memperlihatkan kecenderungan pohon tunggal untuk *overfitting* dibanding model linier terregularisasi.
5. **Analisis Biaya Risiko:** Pada skenario rasio biaya `FN:FP = 10:1` dan `20:1`, `LR - SMOTENC` menghasilkan total biaya risiko terendah di antara model kandidat skrining awal.

### Rekomendasi Bisnis & Skrining
- Gunakan **`LR - SMOTENC`** sebagai kandidat utama alat bantu skrining awal (Recall 80%, F1-Score tertinggi 0,2410, FP paling rendah di kelasnya).
- Perlakukan seluruh prediksi positif sebagai **sinyal prioritas pemeriksaan medis lanjutan**, bukan diagnosis klinis final.
- Sesuaikan *threshold* probabilitas berdasarkan kapasitas klinik dan rasio biaya FN:FP yang disepakati.

### Kontributor & Pembagian Peran — Kelompok 5 (UMB)
| No | Nama & NIM | Peran | Tanggung Jawab Utama |
|---:|---|---|---|
| 1 | **Arjuna Putra Raspati Pinayungan** (`41525010139`) | Project Lead & Data Governance | Koordinasi proyek, perumusan masalah, integrasi hasil, manajemen GitHub, & tata kelola pengerjaan |
| 2 | **Bayu Samudra B** (`41525010020`) | Machine Learning Modeler & Full-Stack Developer | Pembangunan, pelatihan, & evaluasi Logistic Regression, Decision Tree, dan Random Forest (Class Weight, SMOTE, SMOTENC), Error Analysis, serta pengembangan aplikasi web dashboard lokal |
| 3 | **Valiant Tegar Pratomo** (`41525010168`) | Data Analyst | Eksplorasi data (EDA), statistik deskriptif, analisis distribusi kelas, & interpretasi temuan |
| 4 | **Muhammad Hafiz Azvi** (`41525010108`) | Dashboard & Report | Visualisasi hasil, penyusunan & revisi laporan artikel ilmiah, ringkasan rekomendasi, & materi presentasi |
| 5 | **Pandu Pratama** (`41525010045`) | Data Preprocessing | Pemeriksaan kualitas data, imputasi missing value, encoding, scaling, & pembagian data |

**Tautan Resmi Kelompok 5:**
- GitHub: https://github.com/Arjuna401/sains-data-mini-project-kelompok-5
- Google Colab Kelompok 5: https://colab.research.google.com/drive/16uJXoVjCXrD39-8kt4rw2AEJ8s-AEKsj
"""
    )

    st.warning(
        "Catatan: Aplikasi dashboard ini merupakan karya akademik Mini Project Sains Data (W152500014) "
        "Universitas Mercu Buana dan bukan alat diagnosis medis."
    )

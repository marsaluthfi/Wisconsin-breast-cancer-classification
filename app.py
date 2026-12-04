# Library untuk membaca data, membuat grafik, dan membangun model machine learning.
import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE


# Mengatur judul halaman dan menggunakan layout lebar agar tabel serta grafik lebih nyaman dilihat.
st.set_page_config(
    page_title="Breast Cancer Wisconsin | SVM + PCA",
    layout="wide",
)

st.title("Breast Cancer Wisconsin")
st.subheader("Klasifikasi SVM dengan PCA 90%")
st.write(
    "Aplikasi pembelajaran untuk melihat proses pembersihan dataset, "
    "reduksi dimensi PCA, dan evaluasi model SVM."
)


# Nama fitur dan label kelas yang digunakan oleh dataset Breast Cancer Wisconsin.
FEATURE_COLUMNS = [
    "Clump_Thickness",
    "Uniformity_of_Cell_Size",
    "Uniformity_of_Cell_Shape",
    "Marginal_Adhesion",
    "Single_Epithelial_Cell_Size",
    "Bare_Nuclei",
    "Bland_Chromatin",
    "Normal_Nucleoli",
    "Mitoses",
]

ALL_COLUMNS = ["Sample_code_number", *FEATURE_COLUMNS, "Class"]
CLASS_NAMES = {0: "Benign", 1: "Malignant"}


def train_vanilla_sgd(features, target, learning_rate=0.01, epochs=1000):
    """Melatih logistic regression sederhana dengan SGD manual."""
    rng = np.random.default_rng(42)
    weights = np.zeros(features.shape[1])
    bias = 0.0

    for _ in range(epochs):
        indices = rng.permutation(len(features))
        for index in indices:
            row = features[index]
            probability = 1 / (1 + np.exp(-np.clip(row @ weights + bias, -500, 500)))
            error = target[index] - probability
            weights += learning_rate * error * row
            bias += learning_rate * error

    return weights, bias


def predict_vanilla_sgd(features, weights, bias):
    """Menghasilkan probabilitas kelas 1 dari model SGD manual."""
    scores = features @ weights + bias
    return 1 / (1 + np.exp(-np.clip(scores, -500, 500)))


@st.cache_data
def load_data():
    """Mengunduh dataset UCI dan membacanya sebagai DataFrame."""
    url = (
        "https://archive.ics.uci.edu/ml/"
        "machine-learning-databases/"
        "breast-cancer-wisconsin/"
        "breast-cancer-wisconsin.data"
    )
    return pd.read_csv(
        url,
        header=None,
        names=ALL_COLUMNS,
        na_values="?",
    )


@st.cache_data
def preprocess_data(data):
    """Membersihkan data, mengubah label kelas, lalu memisahkan X dan y."""
    cleaned = data.copy()
    cleaned["Bare_Nuclei"] = pd.to_numeric(
        cleaned["Bare_Nuclei"],
        errors="coerce",
    )
    cleaned["Bare_Nuclei"] = cleaned["Bare_Nuclei"].fillna(
        cleaned["Bare_Nuclei"].median()
    )
    cleaned = cleaned.drop_duplicates().drop(
        columns=["Sample_code_number"],
        errors="ignore",
    )
    cleaned["Class"] = cleaned["Class"].map({2: 0, 4: 1})
    cleaned = cleaned.dropna().reset_index(drop=True)

    features = cleaned[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    valid_rows = features.notna().all(axis=1) & cleaned["Class"].notna()
    features = features.loc[valid_rows].reset_index(drop=True)
    target = cleaned.loc[valid_rows, "Class"].astype(int).reset_index(drop=True)
    cleaned = cleaned.loc[valid_rows].reset_index(drop=True)
    return cleaned, features, target


try:
    # Memuat dan membersihkan dataset. Aplikasi dihentikan jika dataset gagal diambil.
    raw_data = load_data()
    clean_data, X, y = preprocess_data(raw_data)
except Exception as error:
    st.error(f"Dataset tidak dapat dimuat: {error}")
    st.info("Periksa koneksi internet, lalu jalankan ulang aplikasi.")
    st.stop()


# Membagi data menjadi data training dan testing dengan proporsi 80:20.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# Scaling dipelajari dari training saja; SMOTE menambah sampel kelas minoritas
# pada training. Data testing tetap asli untuk evaluasi yang tidak bias.
scaler = StandardScaler()
scaled_train = scaler.fit_transform(X_train)
scaled_test = scaler.transform(X_test)
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(
    scaled_train,
    y_train,
)

# Pipeline PCA 90% dan SVM RBF dilatih menggunakan data training hasil SMOTE.
model = Pipeline(
    [
        (
            "pca",
            PCA(
                n_components=0.90,
                svd_solver="full",
            ),
        ),
        (
            "svm",
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=42,
            ),
        ),
    ]
)
# Melatih pipeline hanya menggunakan data training.
model.fit(X_train_balanced, y_train_balanced)

# Mengambil hasil transformasi untuk metrik model dan analisis visual PCA.
pca_model = model.named_steps["pca"]
y_probability = model.predict_proba(scaled_test)[:, 1]

# Melatih dua model pembanding seperti pada file referensi.
sgd_weights, sgd_bias = train_vanilla_sgd(
    X_train_balanced,
    np.asarray(y_train_balanced),
)
sgd_probability = predict_vanilla_sgd(scaled_test, sgd_weights, sgd_bias)

lbfgs_model = LogisticRegression(
    solver="lbfgs",
    penalty=None,
    max_iter=1000,
    random_state=42,
)
lbfgs_model.fit(X_train_balanced, y_train_balanced)
lbfgs_probability = lbfgs_model.predict_proba(scaled_test)[:, 1]

pca_full = PCA().fit(X_train_balanced)
explained_variance = pca_full.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)
pca_2d = PCA(n_components=2).fit(X_train_balanced)
train_pca_2d = pca_2d.transform(X_train_balanced)
loadings = pd.DataFrame(
    pca_2d.components_.T,
    index=FEATURE_COLUMNS,
    columns=["PC1", "PC2"],
)

# Kontrol sidebar untuk melihat perubahan hasil ketika threshold prediksi digeser.
threshold = st.sidebar.slider(
    "Threshold prediksi Malignant",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
)
st.sidebar.caption(
    "Threshold lebih rendah biasanya meningkatkan Recall, tetapi dapat menambah False Positive."
)
st.sidebar.write("**Konfigurasi model**")
st.sidebar.write("SVM kernel RBF, class weight balanced")
st.sidebar.write("PCA mempertahankan 90% variansi")
st.sidebar.write("Pembagian data: 80% training dan 20% testing")

# Mengubah probabilitas menjadi kelas, lalu menghitung metrik evaluasi model.
y_pred = (y_probability >= threshold).astype(int)
accuracy = accuracy_score(y_test, y_pred)
balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_probability)
loss = log_loss(y_test, y_probability)
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

# Menyusun metrik tiga model agar performanya dapat dibandingkan.
comparison_probabilities = {
    "Vanilla SGD": sgd_probability,
    "L-BFGS": lbfgs_probability,
    "SVM + PCA 90%": y_probability,
}
comparison_rows = []
for model_name, probabilities in comparison_probabilities.items():
    predictions = (probabilities >= 0.50).astype(int)
    comparison_rows.append(
        {
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "Balanced Accuracy": balanced_accuracy_score(y_test, predictions),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
            "Log Loss": log_loss(y_test, probabilities),
        }
    )
comparison_df = pd.DataFrame(comparison_rows)

# Tab memisahkan informasi dataset, analisis PCA, dan evaluasi model.
(
    tab_data,
    tab_pca,
    tab_comparison,
    tab_evaluation,
    tab_prediction,
    tab_conclusion,
    tab_group,
) = st.tabs(
    [
        "Dataset",
        "Analisis PCA",
        "Perbandingan Model",
        "Evaluasi Model",
        "Coba Prediksi",
        "Kesimpulan",
        "Kelompok & Referensi",
    ]
)

with tab_data:
    # Menampilkan ukuran data, distribusi kelas, statistik, dan data bersih.
    st.header("1. Dataset dan preprocessing")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Data bersih", len(clean_data))
    metric_columns[1].metric("Jumlah fitur", X.shape[1])
    metric_columns[2].metric("Benign", int((y == 0).sum()))
    metric_columns[3].metric("Malignant", int((y == 1).sum()))

    st.write(
        "Nilai `?` pada kolom Bare_Nuclei diubah menjadi median. "
        "ID sampel tidak digunakan sebagai fitur prediksi, lalu label 2 dan 4 "
        "diubah menjadi 0 (Benign) dan 1 (Malignant)."
    )
    st.write(
        f"Setelah StandardScaler dan SMOTE, data training berjumlah "
        f"{len(y_train_balanced)} baris. Data testing tetap berjumlah "
        f"{len(y_test)} baris tanpa oversampling."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Distribusi kelas")
        distribution = pd.DataFrame(
            {
                "Kelas": ["Benign", "Malignant"],
                "Jumlah": [int((y == 0).sum()), int((y == 1).sum())],
            }
        )
        st.caption("Grafik batang distribusi kelas pada dataset bersih.")
        st.bar_chart(distribution.set_index("Kelas"))
        st.caption("Tabel statis ringkasan jumlah tiap kelas.")
        st.table(distribution)
        st.dataframe(distribution, use_container_width=True, hide_index=True)
        st.subheader("Distribusi training setelah SMOTE")
        balanced_counts = pd.Series(y_train_balanced).value_counts().sort_index()
        balanced_distribution = pd.DataFrame(
            {
                "Kelas": ["Benign", "Malignant"],
                "Jumlah": [
                    int(balanced_counts.get(0, 0)),
                    int(balanced_counts.get(1, 0)),
                ],
            }
        )
        st.bar_chart(balanced_distribution.set_index("Kelas"))
    with right:
        st.subheader("Statistik fitur")
        st.dataframe(X.describe().round(2), use_container_width=True)

    with st.expander("Lihat data hasil preprocessing"):
        st.dataframe(clean_data, use_container_width=True, hide_index=True)

    st.download_button(
        "Download dataset hasil preprocessing (CSV)",
        data=clean_data.to_csv(index=False).encode("utf-8-sig"),
        file_name="breast_cancer_wisconsin_preprocessed.csv",
        mime="text/csv",
        help="Unduh seluruh data bersih yang ditampilkan pada aplikasi.",
    )

with tab_pca:
    # Menjelaskan jumlah komponen PCA dan informasi yang berhasil dipertahankan.
    st.header("2. Analisis PCA")
    pca_columns = st.columns(3)
    pca_columns[0].metric("Fitur sebelum PCA", X.shape[1])
    pca_columns[1].metric("Komponen PCA SVM", pca_model.n_components_)
    pca_columns[2].metric(
        "Variansi dipertahankan",
        f"{pca_model.explained_variance_ratio_.sum() * 100:.2f}%",
    )

    left, right = st.columns(2)
    with left:
        # Grafik ini menunjukkan akumulasi informasi saat jumlah komponen bertambah.
        fig, ax = plt.subplots(figsize=(7, 4))
        components = np.arange(1, len(cumulative_variance) + 1)
        ax.plot(components, cumulative_variance, marker="o")
        ax.axhline(0.90, linestyle="--", color="tab:red", label="Target 90%")
        ax.set_title("Cumulative explained variance")
        ax.set_xlabel("Jumlah komponen")
        ax.set_ylabel("Variansi kumulatif")
        ax.set_xticks(components)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.25)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

        variance_data = pd.DataFrame(
            {
                "Komponen": components,
                "Variansi per komponen": explained_variance,
                "Variansi kumulatif": cumulative_variance,
            }
        )
        st.caption("Grafik garis interaktif untuk variansi kumulatif PCA.")
        st.line_chart(
            variance_data,
            x="Komponen",
            y="Variansi kumulatif",
        )
        st.caption("Grafik area untuk melihat akumulasi variansi PCA.")
        st.area_chart(
            variance_data,
            x="Komponen",
            y="Variansi kumulatif",
        )
    with right:
        # Scree plot menunjukkan kontribusi variansi dari setiap komponen PCA.
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(components, explained_variance, marker="o")
        ax.set_title("Scree plot PCA")
        ax.set_xlabel("Principal component")
        ax.set_ylabel("Explained variance ratio")
        ax.set_xticks(components)
        ax.grid(alpha=0.25)
        st.pyplot(fig)
        plt.close(fig)

    left, right = st.columns(2)
    with left:
        # Proyeksi 2D membantu melihat pola pemisahan kelas pada dua komponen pertama.
        fig, ax = plt.subplots(figsize=(7, 5))
        for class_value, class_name in CLASS_NAMES.items():
            # PCA dibuat dari data training setelah SMOTE, jadi mask harus memakai label yang sama.
            selected = np.asarray(y_train_balanced) == class_value
            ax.scatter(
                train_pca_2d[selected, 0],
                train_pca_2d[selected, 1],
                label=class_name,
                alpha=0.65,
            )
        ax.set_title("Proyeksi 2D PCA pada data training")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(alpha=0.25)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
    with right:
        # Loadings menunjukkan kontribusi fitur asli terhadap PC1 dan PC2.
        st.subheader("Kontribusi fitur terhadap PC1 dan PC2")
        ordered_loadings = loadings.reindex(
            loadings.abs().max(axis=1).sort_values(ascending=False).index
        )
        st.dataframe(ordered_loadings.round(4), use_container_width=True)

    # Demonstrasi chart deklaratif Altair dan Vega-Lite memakai proyeksi PCA yang sama.
    pca_chart_data = pd.DataFrame(
        {
            "PC1": train_pca_2d[:, 0],
            "PC2": train_pca_2d[:, 1],
            "Kelas": [CLASS_NAMES[int(value)] for value in y_train_balanced],
        }
    )
    st.subheader("Grafik interaktif PCA")
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.caption("Altair: titik PCA diwarnai berdasarkan kelas.")
        altair_chart = (
            alt.Chart(pca_chart_data)
            .mark_circle(size=55, opacity=0.65)
            .encode(
                x=alt.X("PC1:Q", title="Principal Component 1"),
                y=alt.Y("PC2:Q", title="Principal Component 2"),
                color=alt.Color("Kelas:N"),
                tooltip=["Kelas", "PC1", "PC2"],
            )
            .interactive()
        )
        st.altair_chart(altair_chart, use_container_width=True)
    with chart_right:
        st.caption("Vega-Lite: spesifikasi grafik PCA dengan tooltip interaktif.")
        vega_spec = {
            "mark": {"type": "point", "filled": True, "opacity": 0.65},
            "encoding": {
                "x": {"field": "PC1", "type": "quantitative", "title": "PC1"},
                "y": {"field": "PC2", "type": "quantitative", "title": "PC2"},
                "color": {"field": "Kelas", "type": "nominal"},
                "tooltip": [
                    {"field": "Kelas", "type": "nominal"},
                    {"field": "PC1", "type": "quantitative"},
                    {"field": "PC2", "type": "quantitative"},
                ],
            },
            "data": {"values": pca_chart_data.to_dict(orient="records")},
        }
        st.vega_lite_chart(vega_spec, use_container_width=True)

    st.caption("Plotly: grafik PCA interaktif dengan zoom dan hover.")
    plotly_chart = px.scatter(
        pca_chart_data,
        x="PC1",
        y="PC2",
        color="Kelas",
        hover_data=["PC1", "PC2"],
        title="Proyeksi PCA dua dimensi",
    )
    st.plotly_chart(plotly_chart, use_container_width=True)

    st.subheader("Peta geografis")
    st.info(
        "Dataset Breast Cancer Wisconsin tidak menyediakan kolom lintang dan "
        "bujur. Komponen PCA bukan koordinat geografis, jadi peta `st.map()` "
        "tidak dapat ditampilkan secara bermakna untuk data ini."
    )

with tab_comparison:
    # Membandingkan model referensi dengan threshold standar 0.50.
    st.header("3. Perbandingan tiga model")
    st.write(
        "Vanilla SGD adalah logistic regression dengan pembaruan bobot manual. "
        "L-BFGS menggunakan solver Scikit-Learn, sedangkan SVM + PCA memakai "
        "pipeline yang menjadi model utama aplikasi."
    )

    st.dataframe(
        comparison_df.set_index("Model").round(4),
        use_container_width=True,
    )

    chart_columns = st.columns(2)
    for chart_column, metric_name in zip(
        chart_columns,
        ["Accuracy", "Recall"],
    ):
        with chart_column:
            st.subheader(f"Perbandingan {metric_name}")
            chart_data = comparison_df.set_index("Model")[[metric_name]]
            st.bar_chart(chart_data)

    chart_columns = st.columns(2)
    for chart_column, metric_name in zip(
        chart_columns,
        ["ROC-AUC", "Log Loss"],
    ):
        with chart_column:
            st.subheader(f"Perbandingan {metric_name}")
            chart_data = comparison_df.set_index("Model")[[metric_name]]
            st.bar_chart(chart_data)

    best_model = comparison_df.sort_values(
        ["Recall", "ROC-AUC"],
        ascending=False,
    ).iloc[0]
    st.info(
        f"Berdasarkan Recall lalu ROC-AUC, model terbaik pada threshold 0.50 "
        f"adalah **{best_model['Model']}**."
    )

with tab_evaluation:
    # Menampilkan metrik, confusion matrix, ROC curve, dan classification report.
    st.header("4. Evaluasi SVM + PCA")
    st.write(
        "Threshold digunakan untuk mengubah probabilitas Malignant menjadi "
        "kelas prediksi. ROC-AUC dan Log Loss tetap dihitung dari probabilitas "
        "model, sehingga tidak berubah saat threshold digeser."
    )

    metric_columns = st.columns(6)
    metrics = [
        ("Accuracy", accuracy),
        ("Balanced Accuracy", balanced_accuracy),
        ("Precision", precision),
        ("Recall", recall),
        ("F1-Score", f1),
        ("ROC-AUC", roc_auc),
    ]
    for column, (label, value) in zip(metric_columns, metrics):
        column.metric(label, f"{value * 100:.2f}%")
    st.metric("Log Loss", f"{loss:.4f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix")
        fig, ax = plt.subplots(figsize=(6, 5))
        image = ax.imshow(cm, cmap="Blues")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("Confusion Matrix SVM + PCA")
        ax.set_xlabel("Prediksi model")
        ax.set_ylabel("Kelas sebenarnya")
        ax.set_xticks([0, 1], ["Benign", "Malignant"])
        ax.set_yticks([0, 1], ["Benign", "Malignant"])
        for row in range(2):
            for column in range(2):
                ax.text(column, row, cm[row, column], ha="center", va="center")
        st.pyplot(fig)
        plt.close(fig)
        tn, fp, fn, tp = cm.ravel()
        st.write(f"True Negative: {tn} | False Positive: {fp}")
        st.write(f"False Negative: {fn} | True Positive: {tp}")
    with right:
        st.subheader("ROC curve")
        fpr, tpr, _ = roc_curve(y_test, y_probability)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve SVM + PCA")
        ax.grid(alpha=0.25)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Classification report")
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Benign", "Malignant"],
        output_dict=True,
        zero_division=0,
    )
    st.dataframe(
        pd.DataFrame(report).transpose().round(4),
        use_container_width=True,
    )

    if fn > 0:
        st.warning(
            f"Terdapat {fn} False Negative: data Malignant diprediksi sebagai Benign. "
            "Dalam konteks pembelajaran medis, Recall perlu diperhatikan."
        )
    else:
        st.success("Tidak ada False Negative pada threshold yang dipilih.")

with tab_prediction:
    # Form mengumpulkan sembilan nilai fitur sebelum menjalankan prediksi.
    st.header("5. Coba prediksi satu sampel")
    st.write(
        "Masukkan nilai sembilan fitur sesuai skala dataset dari 1 sampai 10, lalu tekan "
        "Prediksi. Form menahan input sampai tombol diklik."
    )

    with st.form("prediction_form"):
        input_columns = st.columns(3)
        input_values = {}
        for index, feature_name in enumerate(FEATURE_COLUMNS):
            with input_columns[index % 3]:
                input_values[feature_name] = st.number_input(
                    feature_name.replace("_", " "),
                    min_value=1,
                    max_value=10,
                    value=1,
                    step=1,
                    help="Masukkan nilai fitur pada rentang 1 sampai 10.",
                )
        submitted = st.form_submit_button("Prediksi")

    if submitted:
        sample = pd.DataFrame([input_values], columns=FEATURE_COLUMNS)
        sample_scaled = scaler.transform(sample)
        sample_probability = model.predict_proba(sample_scaled)[0, 1]
        sample_prediction = int(sample_probability >= threshold)
        predicted_class = CLASS_NAMES[sample_prediction]

        if sample_prediction == 1:
            st.warning(f"Model mengklasifikasikan sampel sebagai {predicted_class}.")
        else:
            st.success(f"Model mengklasifikasikan sampel sebagai {predicted_class}.")
        st.metric(
            "Probabilitas model untuk Malignant",
            f"{sample_probability * 100:.2f}%",
        )
        st.caption(
            "Hasil ini hanya demonstrasi model pembelajaran dan tidak dapat digunakan "
            "sebagai diagnosis medis."
        )

with tab_conclusion:
    st.header("6. Kesimpulan")

    best_model = comparison_df.sort_values(
        ["Recall", "ROC-AUC"],
        ascending=False,
    ).iloc[0]
    tn_eval, fp_eval, fn_eval, tp_eval = cm.ravel()
    retained_variance = pca_model.explained_variance_ratio_.sum() * 100

    summary_cols = st.columns(4)
    summary_cols[0].metric("Data bersih", len(clean_data))
    summary_cols[1].metric(
        "Reduksi PCA 90%",
        f"{pca_model.n_components_} / {X.shape[1]} fitur",
    )
    summary_cols[2].metric("Model terbaik (0.50)", best_model["Model"])
    summary_cols[3].metric(
        f"Recall SVM (thr {threshold:.2f})",
        f"{recall * 100:.2f}%",
    )

    st.subheader("Ringkasan Hasil")
    st.markdown(
        f"""
        1. **Preprocessing & Penyeimbangan Data**: Dataset Breast Cancer Wisconsin dibersihkan menjadi **{len(clean_data)} baris** dengan **{X.shape[1]} fitur** (imputasi median pada `Bare_Nuclei`, penghapusan duplikat dan `Sample_code_number`). Data dibagi **80% training ({len(y_train)} baris)** dan **20% testing ({len(y_test)} baris)**, kemudian SMOTE menyeimbangkan data training menjadi **{len(y_train_balanced)} baris** sementara data testing tetap asli.
        2. **Reduksi Dimensi PCA**: PCA dengan target variansi 90% mereduksi **{X.shape[1]} fitur** menjadi **{pca_model.n_components_} komponen utama** dengan variansi informasi yang dipertahankan sebesar **{retained_variance:.2f}%**.
        3. **Perbandingan Model (Threshold 0.50)**: Berdasarkan prioritas metrik medis (**Recall** lalu **ROC-AUC**), model terbaik adalah **{best_model['Model']}** dengan Recall **{best_model['Recall'] * 100:.2f}%**, Accuracy **{best_model['Accuracy'] * 100:.2f}%**, Balanced Accuracy **{best_model['Balanced Accuracy'] * 100:.2f}%**, dan ROC-AUC **{best_model['ROC-AUC'] * 100:.2f}%**.
        4. **Evaluasi SVM + PCA pada Threshold {threshold:.2f}**: Model menghasilkan Accuracy **{accuracy * 100:.2f}%**, Balanced Accuracy **{balanced_accuracy * 100:.2f}%**, Precision **{precision * 100:.2f}%**, Recall **{recall * 100:.2f}%**, F1-Score **{f1 * 100:.2f}%**, ROC-AUC **{roc_auc * 100:.2f}%**, dan Log Loss **{loss:.4f}** (True Positive: **{tp_eval}**, True Negative: **{tn_eval}**, False Positive: **{fp_eval}**, False Negative: **{fn_eval}**).
        """
    )

    if fn_eval == 0:
        st.success(
            f"Pada threshold {threshold:.2f}, model SVM + PCA tidak menghasilkan False Negative "
            "sehingga seluruh kasus Malignant pada data uji berhasil terdeteksi."
        )
    else:
        st.warning(
            f"Pada threshold {threshold:.2f}, masih terdapat {fn_eval} False Negative. "
            "Menurunkan threshold di sidebar dapat meningkatkan Recall agar kasus Malignant tidak terlewat, "
            "meski berpotensi menambah False Positive."
        )

    st.info(
        "Keseluruhan pipeline (StandardScaler → SMOTE pada data training → PCA 90% → SVM RBF) "
        "menunjukkan performa klasifikasi yang baik untuk studi pembelajaran machine learning, "
        "namun tetap bukan pengganti diagnosis medis profesional."
    )

with tab_group:
    st.header("Kelompok")
    team_members = pd.DataFrame(
        [
            {"Nama": "Adhitia Tri Andhika Rudolfo", "NIM": "241011400660"},
            {"Nama": "Marsa Luthfi Febrian", "NIM": "241011402251"},
            {"Nama": "Raihan Fradita", "NIM": "241011400656"},
        ]
    )
    st.dataframe(team_members, use_container_width=True, hide_index=True)

    st.header("Referensi")
    st.markdown(
        """
        - [UCI Machine Learning Repository — Breast Cancer Wisconsin (Original)](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original)
        - [Streamlit — `st.download_button`](https://docs.streamlit.io/develop/api-reference/widgets/st.download_button)
        - [pandas — `DataFrame.to_csv`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html)
        - [scikit-learn — PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
        - [scikit-learn — SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)
        """
    )

st.caption(
    "Aplikasi ini untuk demonstrasi pembelajaran machine learning, bukan alat diagnosis medis."
)

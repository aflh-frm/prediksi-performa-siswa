from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

BASE = Path(__file__).parent
TARGET = "Performance Index"

st.set_page_config(page_title="Prediksi Performance Index Siswa", page_icon="🎓", layout="centered")


@st.cache_resource
def load_everything():
    """Muat data, scaler, dan model. Jika file model tidak bisa dimuat
    (mis. beda versi scikit-learn), model dilatih ulang dengan langkah yang sama seperti notebook."""
    df = pd.read_csv(BASE / "Student_Performance.csv")
    df["Extracurricular Activities"] = df["Extracurricular Activities"].map({"Yes": 1, "No": 0})
    X = df.drop(TARGET, axis=1)
    y = df[TARGET]
    try:
        scaler = joblib.load(BASE / "scaler.joblib")
        model = joblib.load(BASE / "model.joblib")
        X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns)
    except Exception:
        scaler = MinMaxScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
        X_tr, _, y_tr, _ = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        model = LinearRegression().fit(X_tr, y_tr)
    _, X_te, _, y_te = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    y_pred = model.predict(X_te)
    metrics = {
        "MAE": mean_absolute_error(y_te, y_pred),
        "MSE": mean_squared_error(y_te, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_te, y_pred))),
        "R²": r2_score(y_te, y_pred),
    }
    eval_df = pd.DataFrame({"Nilai Aktual": y_te.values, "Nilai Prediksi": y_pred})
    return model, scaler, list(X.columns), metrics, eval_df, df


model, scaler, columns, metrics, eval_df, df = load_everything()

st.title("🎓 Prediksi Indeks Performa Akademis Siswa")
st.caption("Multiple Linear Regression · Proyek Machine Learning · Aflah Fadlurrahman, Politeknik Caltex Riau")

tab_pred, tab_model = st.tabs(["Prediksi", "Tentang Model"])

with tab_pred:
    st.write("Isi kebiasaan belajar siswa, lalu klik **Prediksi**.")
    c1, c2 = st.columns(2)
    hours = c1.slider("Hours Studied (jam belajar)", 1, 9, 5)
    prev = c2.slider("Previous Scores (nilai sebelumnya)", 40, 99, 70)
    sleep = c1.slider("Sleep Hours (jam tidur)", 4, 9, 7)
    papers = c2.slider("Sample Question Papers Practiced", 0, 9, 4)
    extra = st.radio("Extracurricular Activities (ekstrakurikuler)", ["Yes", "No"], horizontal=True)

    if st.button("Prediksi", type="primary"):
        row = pd.DataFrame([{
            "Hours Studied": hours,
            "Previous Scores": prev,
            "Extracurricular Activities": 1 if extra == "Yes" else 0,
            "Sleep Hours": sleep,
            "Sample Question Papers Practiced": papers,
        }])[columns]
        scaled = pd.DataFrame(scaler.transform(row), columns=columns)
        pred = float(np.clip(model.predict(scaled)[0], 10, 100))
        st.metric("Prediksi Performance Index", f"{pred:.1f}", help="Skala 10–100")
        st.progress(int(round(pred)) / 100)
        st.caption(f"Rata-rata galat model sekitar ±{metrics['MAE']:.2f} poin (MAE pada data uji).")

with tab_model:
    st.subheader("Performa pada 2.000 data uji")
    cols = st.columns(4)
    for col, (name, val) in zip(cols, metrics.items()):
        col.metric(name, f"{val:.4f}")
    st.subheader("Nilai aktual vs prediksi")
    st.scatter_chart(eval_df, x="Nilai Aktual", y="Nilai Prediksi")
    with st.expander("Detail dataset & metode"):
        st.write(
            f"Dataset Student Performance (Kaggle, Nikhil Narayan, 2023): {len(df):,} baris, "
            "5 fitur dan 1 target (Performance Index, skala 10–100). Fitur diskalakan dengan MinMaxScaler, "
            "data dibagi 80:20 (random_state=42), dan model yang dipakai adalah Linear Regression."
        )

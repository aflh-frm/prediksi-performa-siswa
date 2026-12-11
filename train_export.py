"""Latih model persis seperti di notebook, lalu simpan model + scaler.
Jalankan sekali: python train_export.py  (menghasilkan model.joblib dan scaler.joblib)"""
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("Student_Performance.csv")
df["Extracurricular Activities"] = df["Extracurricular Activities"].map({"Yes": 1, "No": 0})
X = df.drop("Performance Index", axis=1)
y = df["Performance Index"]

scaler = MinMaxScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

model = LinearRegression().fit(X_train, y_train)
y_pred = model.predict(X_test)
print("MAE :", round(mean_absolute_error(y_test, y_pred), 4))
print("MSE :", round(mean_squared_error(y_test, y_pred), 4))
print("RMSE:", round(mean_squared_error(y_test, y_pred) ** 0.5, 4))
print("R2  :", round(r2_score(y_test, y_pred), 4))

joblib.dump(model, "model.joblib")
joblib.dump(scaler, "scaler.joblib")
print("Tersimpan: model.joblib, scaler.joblib")

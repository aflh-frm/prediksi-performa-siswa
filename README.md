# Prediksi Indeks Performa Akademis Siswa (Streamlit)

Aplikasi web sederhana untuk Proyek Machine Learning (Multiple Linear Regression).
Pengguna mengisi 5 kebiasaan belajar, aplikasi menampilkan prediksi Performance Index (10–100).

## Isi folder
| File | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit |
| `requirements.txt` | Daftar library untuk server |
| `Student_Performance.csv` | Dataset (dipakai untuk menghitung metrik di tab "Tentang Model") |
| `model.joblib`, `scaler.joblib` | Model dan scaler hasil pelatihan |
| `train_export.py` | Skrip untuk melatih ulang dan membuat `model.joblib` + `scaler.joblib` |

## Jalankan di komputer sendiri
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud (gratis)
1. Buat repositori **publik** baru di GitHub (mis. `prediksi-performa-siswa`).
2. Upload semua file di folder ini ke repositori tersebut (tombol *Add file → Upload files*).
3. Buka https://share.streamlit.io lalu login dengan akun GitHub.
4. Klik **Create app** → pilih repositori, branch `main`, dan *Main file path* = `app.py`.
5. Klik **Deploy**. Setelah beberapa menit, Anda mendapat link seperti `https://namaapp.streamlit.app`.
6. Tempel link itu di laporan dan kumpulkan di Classroom.

Catatan: jika `model.joblib` gagal dimuat karena beda versi scikit-learn di server, aplikasi otomatis
melatih ulang model dengan langkah yang sama seperti notebook, jadi hasilnya tetap sama.

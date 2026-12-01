# Klasifikasi Kelayakan Air Minum (Flask + Railway)

Aplikasi web berbasis Flask yang memuat model Random Forest (`model_rf_potability.pkl`).

## Struktur
```
app.py                  # aplikasi Flask (halaman, /predict, /api/predict, /health)
templates/index.html    # tampilan formulir dan hasil
static/style.css
model_rf_potability.pkl # model hasil notebook Colab
ranges.json             # min, median, maks tiap fitur (dari notebook)
requirements.txt
Procfile                # perintah start untuk Railway (gunicorn)
.python-version
```

## Jalankan lokal
```
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app.py                 # buka http://localhost:5000
```

## Contoh API
```
curl -X POST http://localhost:5000/api/predict -H "Content-Type: application/json" \
  -d '{"ph":7,"Hardness":196,"Solids":20900,"Chloramines":7,"Sulfate":333,"Conductivity":421,"Organic_carbon":14,"Trihalomethanes":66,"Turbidity":3.9}'
```

## Deploy ke Railway
1. Unggah folder ini ke repositori GitHub (pastikan `model_rf_potability.pkl` ikut ter-commit).
2. Di Railway: New Project, Deploy from GitHub repo, pilih repositori tersebut.
3. Railway membaca `requirements.txt` dan `Procfile`; variabel `PORT` diisi otomatis.
4. Buka Settings, Networking, lalu Generate Domain untuk mendapat tautan publik.
5. (Opsional) Isi Healthcheck Path dengan `/health`.

## PENTING: samakan versi pustaka dengan saat model dilatih
File `.pkl` hanya aman dibaca oleh versi scikit-learn dan numpy yang sama dengan saat model dilatih.
Jika Python lokal berbeda dari Colab, latih ulang model di lingkungan lokal:

```
pip install flask gunicorn scikit-learn pandas numpy joblib scipy
python train_model.py --data water_potability.csv
pip freeze | findstr /i "flask gunicorn scikit-learn numpy pandas joblib scipy"   # Windows
```
Salin versi hasil `pip freeze` ke `requirements.txt` (dengan `==`), dan samakan `.python-version`
dengan versi Python lokal (misalnya `3.10`). Model hasil `train_model.py` otomatis menimpa
`model_rf_potability.pkl` dan `ranges.json`.

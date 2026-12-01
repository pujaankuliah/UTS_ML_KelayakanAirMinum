import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL = joblib.load(os.path.join(BASE_DIR, "model_rf_potability.pkl"))
with open(os.path.join(BASE_DIR, "ranges.json")) as f:
    RANGES = json.load(f)  # {fitur: [min, median, max]}

# urutan fitur harus sama dengan saat pelatihan
def find_bg():
    """Pakai foto Anda sendiri jika ada: simpan sebagai static/bg.jpg (atau .jpeg/.png/.webp)."""
    for ext in ("jpg", "jpeg", "png", "webp"):
        if os.path.exists(os.path.join(BASE_DIR, "static", f"bg.{ext}")):
            return f"bg.{ext}"
    return None


BG_FILE = find_bg()

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
LABELS = {
    "ph": ("pH", ""), "Hardness": ("Hardness", "mg/L"), "Solids": ("Solids (TDS)", "ppm"),
    "Chloramines": ("Chloramines", "ppm"), "Sulfate": ("Sulfate", "mg/L"),
    "Conductivity": ("Conductivity", "µS/cm"), "Organic_carbon": ("Organic carbon", "ppm"),
    "Trihalomethanes": ("Trihalomethanes", "µg/L"), "Turbidity": ("Turbidity", "NTU"),
}
THRESHOLD = 0.5
# contoh isian yang ditampilkan sebagai petunjuk (placeholder); kolom dibiarkan kosong
EXAMPLES = {"ph": "7.0", "Hardness": "196", "Solids": "20000", "Chloramines": "7.1", "Sulfate": "333",
            "Conductivity": "420", "Organic_carbon": "14", "Trihalomethanes": "66", "Turbidity": "4.0"}
HINTS = {"ph": "Tingkat keasaman", "Hardness": "Kesadahan air", "Solids": "Total zat terlarut",
         "Chloramines": "Sisa disinfektan", "Sulfate": "Kadar sulfat", "Conductivity": "Daya hantar listrik",
         "Organic_carbon": "Karbon organik", "Trihalomethanes": "Hasil samping klorinasi",
         "Turbidity": "Tingkat kekeruhan"}


def parse_inputs(source):
    """Ubah input (form atau JSON) menjadi dict float. Kembalikan (nilai, error, peringatan, kolom_bermasalah)."""
    values, errors, warnings, bad = {}, [], [], set()
    for key in FEATURES:
        raw = source.get(key)
        name = LABELS[key][0]
        if raw is None or str(raw).strip() == "":
            errors.append(f"{name} wajib diisi."); bad.add(key)
            continue
        try:
            val = float(str(raw).replace(",", "."))
        except ValueError:
            errors.append(f"{name} harus berupa angka."); bad.add(key)
            continue
        if val != val or val in (float("inf"), float("-inf")):
            errors.append(f"{name} tidak valid."); bad.add(key)
            continue
        if val < 0:
            errors.append(f"{name} tidak boleh negatif."); bad.add(key)
            continue
        if key == "ph" and val > 14:
            errors.append("pH harus berada pada rentang 0 sampai 14."); bad.add(key)
            continue
        lo, _, hi = RANGES[key]
        if val < lo or val > hi:
            warnings.append(f"{name} ({val:g}) berada di luar rentang data latih ({lo:g} – {hi:g}).")
        values[key] = val
    return values, errors, warnings, bad


def predict(values):
    row = pd.DataFrame([[values[k] for k in FEATURES]], columns=FEATURES)
    proba = float(MODEL.predict_proba(row)[0, 1])
    return proba, int(proba >= THRESHOLD)


def render(values, result=None, errors=(), warnings=(), bad=(), status=200):
    return render_template("index.html", features=FEATURES, labels=LABELS, values=values, ranges=RANGES,
                           examples=EXAMPLES, hints=HINTS, result=result, errors=errors,
                           warnings=warnings, bad=bad, bg_file=BG_FILE), status


@app.route("/")
def index():
    return render({})  # kolom dibiarkan kosong; contoh tampil sebagai placeholder


@app.route("/predict", methods=["POST"])
def predict_form():
    values, errors, warnings, bad = parse_inputs(request.form)
    result = None
    if not errors:
        proba, label = predict(values)
        result = {"proba": proba, "percent": round(proba * 100, 1), "label": label,
                  "text": "Diprediksi LAYAK minum" if label else "Diprediksi TIDAK layak minum"}
    shown = {k: request.form.get(k, "") for k in FEATURES}
    return render(shown, result, errors, warnings, bad, 400 if errors else 200)


@app.route("/api/predict", methods=["POST"])
def predict_api():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Kirim JSON berisi sembilan fitur."}), 400
    values, errors, warnings, _ = parse_inputs(payload)
    if errors:
        return jsonify({"error": errors}), 400
    proba, label = predict(values)
    return jsonify({"potable": bool(label), "probability_potable": round(proba, 4),
                    "threshold": THRESHOLD, "warnings": warnings})


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)

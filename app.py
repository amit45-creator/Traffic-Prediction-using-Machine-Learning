from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request


BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)

model = joblib.load(BASE_DIR / "model.pkl")
scaler = joblib.load(BASE_DIR / "scaler.pkl")
le_holiday = joblib.load(BASE_DIR / "le_holiday.pkl")
le_weather = joblib.load(BASE_DIR / "le_weather.pkl")

FEATURE_COLUMNS = [
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
]


def _has_nan_label(encoder):
    return any(pd.isna(label) for label in encoder.classes_)


def _normalize_holiday(value):
    if value is None:
      return np.nan if _has_nan_label(le_holiday) else value

    cleaned = str(value).strip()
    if cleaned.lower() in {"none", "null", ""} and _has_nan_label(le_holiday):
        return np.nan
    return cleaned


def _normalize_weather(value):
    if value is None:
        return value
    return str(value).strip()


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Invalid or missing JSON payload."}), 400

    try:
        holiday_value = _normalize_holiday(payload["holiday"])
        weather_value = _normalize_weather(payload["weather_main"])

        row = {
            "holiday": le_holiday.transform([holiday_value])[0],
            "temp": float(payload["temp"]),
            "rain_1h": float(payload["rain_1h"]),
            "snow_1h": float(payload["snow_1h"]),
            "clouds_all": float(payload["clouds_all"]),
            "weather_main": le_weather.transform([weather_value])[0],
            "hour": int(payload["hour"]),
            "day_of_week": int(payload["day_of_week"]),
            "month": int(payload["month"]),
            "is_weekend": int(payload["is_weekend"]),
        }
    except KeyError as exc:
        return jsonify({"error": f"Missing field: {exc.args[0]}"}), 400
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    input_frame = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    scaled_input = scaler.transform(input_frame)
    prediction = float(model.predict(np.array(scaled_input))[0])

    return jsonify({"prediction": round(prediction, 2)})


if __name__ == "__main__":
    app.run(debug=True)

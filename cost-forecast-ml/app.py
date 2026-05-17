import os
import json
from flask import Flask, request, jsonify

from auth import require_auth, require_auth_or_key, rate_limit
from model import forecaster, compute_forecast_features, LSTMTimeSeriesForecaster, FEATURE_COLS

app = Flask(__name__)

SUPPORTED_MODELS: dict[str, LSTMTimeSeriesForecaster] = {
    "default": forecaster,
}


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": forecaster.model is not None,
        "feature_cols": FEATURE_COLS,
    })


@app.route("/api/predict", methods=["POST"])
@rate_limit
@require_auth
def predict():
    data = request.get_json(silent=True) or {}
    if not data.get("daily_records"):
        return jsonify({"error": "daily_records array required"}), 400

    model_name = data.get("model", "default")
    mdl = SUPPORTED_MODELS.get(model_name, forecaster)

    features = compute_forecast_features(data)
    forecast = mdl.predict(features)

    return jsonify({
        "forecast": forecast,
        "model": model_name,
    })


@app.route("/api/train", methods=["POST"])
@require_auth_or_key
def train():
    data = request.get_json(silent=True) or {}
    series_list = data.get("series", [])
    if not series_list:
        return jsonify({"error": "series array required"}), 400

    model_name = data.get("model", "default")
    if model_name not in SUPPORTED_MODELS:
        mdl = LSTMTimeSeriesForecaster()
        SUPPORTED_MODELS[model_name] = mdl
    else:
        mdl = SUPPORTED_MODELS[model_name]

    result = mdl.train(series_list)
    return jsonify(result)


@app.route("/api/features", methods=["GET"])
def feature_schema():
    return jsonify({
        "features": FEATURE_COLS,
        "sequence_length": 30,
        "description": "Daily cost and usage features for LSTM time-series forecasting",
    })


@app.route("/api/info", methods=["GET"])
def model_info():
    return jsonify({
        "model_loaded": forecaster.model is not None,
        "feature_count": len(FEATURE_COLS),
        "sequence_length": 30,
        "architecture": "LSTM(64)-LSTM(32)-Dense(16)-Dense(1)",
        "activation": "linear (output), relu (hidden)",
        "supported_models": list(SUPPORTED_MODELS.keys()),
    })


if __name__ == "__main__":
    port = int(os.environ.get("COST_FORECAST_ML_PORT", "8096"))
    app.run(host="0.0.0.0", port=port, debug=False)

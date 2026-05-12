"""
Session ML Service — LSTM-based behavioral anomaly detection for user sessions.
Called by the Guardrail API server's session-risk-engine.
"""

import os
import json
from flask import Flask, request, jsonify

from model import detector, compute_features, LSTMAnomalyDetector, FEATURE_COLS

from cost_forecast_model import forecaster as cost_forecaster, compute_forecast_features, LSTMTimeSeriesForecaster, FEATURE_COLS as COST_FEATURE_COLS
from shield_model import detector as shield_detector, compute_shield_features, LSTMShieldDetector, FEATURE_COLS as SHIELD_FEATURE_COLS

app = Flask(__name__)

SUPPORTED_MODELS: dict[str, LSTMAnomalyDetector] = {
    "default": detector,
}

SHIELD_CLASS_LABELS = ["allowed", "flagged", "blocked"]


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": detector.model is not None,
        "feature_cols": FEATURE_COLS,
    })


@app.route("/api/analyze", methods=["POST"])
def analyze():
    """
    Score a single session for anomaly probability.

    Input:
      {
        "session_id": 123,
        "user_id": 456,
        "ip": "1.2.3.4",
        "user_agent": "...",
        "request_count": 150,
        "duration_min": 45,
        "current_risk_score": 0.15,
        "pages_visited": ["/api/..."],
        "action_count": 30,
        "model": "default"        # optional
      }

    Output:
      { "score": 0.0234, "reasons": ["..."], "model": "default" }
    """
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")
    if session_id is None:
        return jsonify({"error": "session_id required"}), 400

    model_name = data.get("model", "default")
    mdl = SUPPORTED_MODELS.get(model_name, detector)

    features = compute_features(data)
    anomaly_score = mdl.predict(features)

    reasons = []
    if anomaly_score > 0.75:
        reasons.append("ML: highly anomalous behavioral pattern")
    elif anomaly_score > 0.50:
        reasons.append("ML: unusual session behavior detected")
    elif anomaly_score > 0.30:
        reasons.append("ML: mild behavioral deviation")

    return jsonify({
        "score": anomaly_score,
        "reasons": reasons,
        "model": model_name,
    })


@app.route("/api/train", methods=["POST"])
def train():
    """
    Train or fine-tune the LSTM model on historical session data.

    Input:
      {
        "sessions": [
          {
            "events": [ { "request_rate": ..., ... }, ... ],
            "is_anomaly": true
          },
          ...
        ],
        "model": "default"
      }
    """
    data = request.get_json(silent=True) or {}
    sessions = data.get("sessions", [])
    if not sessions:
        return jsonify({"error": "sessions array required"}), 400

    model_name = data.get("model", "default")
    if model_name not in SUPPORTED_MODELS:
        mdl = LSTMAnomalyDetector()
        SUPPORTED_MODELS[model_name] = mdl
    else:
        mdl = SUPPORTED_MODELS[model_name]

    result = mdl.train(sessions)
    return jsonify(result)


@app.route("/api/features", methods=["GET"])
def feature_schema():
    """Return the feature columns used by the LSTM model."""
    return jsonify({
        "features": FEATURE_COLS,
        "sequence_length": 10,
        "description": "Session behavioral features for LSTM anomaly detection",
    })


@app.route("/api/metrics", methods=["GET"])
def training_metrics():
    """Return last training metrics (accuracy, AUC, samples)."""
    return jsonify(detector.get_metrics())


@app.route("/api/info", methods=["GET"])
def model_info():
    """Return model metadata."""
    return jsonify({
        "model_loaded": detector.model is not None,
        "feature_count": len(FEATURE_COLS),
        "sequence_length": 10,
        "architecture": "LSTM(64)-LSTM(32)-Dense(16)-Dense(1)",
        "activation": "sigmoid (output), relu (hidden)",
        "supported_models": list(SUPPORTED_MODELS.keys()),
    })


# ── Cost Forecast routes ──────────────────────────────────────────────
COST_FORECAST_MODELS: dict[str, LSTMTimeSeriesForecaster] = {"default": cost_forecaster}


@app.route("/api/cost-forecast/predict", methods=["POST"])
def cost_forecast_predict():
    data = request.get_json(silent=True) or {}
    if not data.get("daily_records"):
        return jsonify({"error": "daily_records array required"}), 400
    mdl = COST_FORECAST_MODELS.get(data.get("model", "default"), cost_forecaster)
    features = compute_forecast_features(data)
    forecast = mdl.predict(features)
    return jsonify({"forecast": forecast, "model": data.get("model", "default")})


@app.route("/api/cost-forecast/train", methods=["POST"])
def cost_forecast_train():
    data = request.get_json(silent=True) or {}
    series_list = data.get("series", [])
    if not series_list:
        return jsonify({"error": "series array required"}), 400
    name = data.get("model", "default")
    if name not in COST_FORECAST_MODELS:
        mdl = LSTMTimeSeriesForecaster()
        COST_FORECAST_MODELS[name] = mdl
    else:
        mdl = COST_FORECAST_MODELS[name]
    return jsonify(mdl.train(series_list))


@app.route("/api/cost-forecast/info", methods=["GET"])
def cost_forecast_info():
    return jsonify({
        "model_loaded": cost_forecaster.model is not None,
        "feature_count": len(COST_FEATURE_COLS),
        "sequence_length": 30,
        "architecture": "LSTM(64)-LSTM(32)-Dense(16)-Dense(1)",
        "activation": "linear (output), relu (hidden)",
    })


# ── Prompt Shield routes ──────────────────────────────────────────────
SHIELD_MODELS: dict[str, LSTMShieldDetector] = {"default": shield_detector}


@app.route("/api/prompt-shield/analyze", methods=["POST"])
def shield_analyze():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "text field required"}), 400
    mdl = SHIELD_MODELS.get(data.get("model", "default"), shield_detector)
    features = compute_shield_features(text)
    confidence, class_id = mdl.predict([features])
    return jsonify({
        "score": confidence,
        "class_id": class_id,
        "label": SHIELD_CLASS_LABELS[class_id] if class_id < len(SHIELD_CLASS_LABELS) else "unknown",
        "features": features,
        "model": data.get("model", "default"),
    })


@app.route("/api/prompt-shield/train", methods=["POST"])
def shield_train():
    data = request.get_json(silent=True) or {}
    samples = data.get("samples", [])
    if not samples:
        return jsonify({"error": "samples array required"}), 400
    name = data.get("model", "default")
    if name not in SHIELD_MODELS:
        mdl = LSTMShieldDetector()
        SHIELD_MODELS[name] = mdl
    else:
        mdl = SHIELD_MODELS[name]
    return jsonify(mdl.train(samples))


@app.route("/api/prompt-shield/info", methods=["GET"])
def shield_info():
    return jsonify({
        "model_loaded": shield_detector.model is not None,
        "feature_count": len(SHIELD_FEATURE_COLS),
        "sequence_length": 5,
        "architecture": "LSTM(64)-LSTM(32)-Dense(16)-Dense(3)",
        "activation": "softmax (output), relu (hidden)",
        "class_labels": SHIELD_CLASS_LABELS,
    })


if __name__ == "__main__":
    port = int(os.environ.get("SESSION_ML_PORT", "8095"))
    app.run(host="0.0.0.0", port=port, debug=False)

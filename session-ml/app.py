"""
Session ML Service — LSTM-based behavioral anomaly detection for user sessions.
Called by the Guardrail API server's session-risk-engine.
"""

import os
import json
from flask import Flask, request, jsonify

from auth import require_auth, require_auth_or_key, rate_limit
from model import (
    detector,
    compute_features,
    LSTMAnomalyDetector,
    FEATURE_COLS,
    ModelNotReadyError,
    allow_runtime_training,
)

from cost_forecast_model import forecaster as cost_forecaster, compute_forecast_features, LSTMTimeSeriesForecaster, FEATURE_COLS as COST_FEATURE_COLS

from xgb_model import classifier as xgb_classifier, extract_xgb_features, XGBThreatClassifier

from ensemble import ensemble as ensemble_engine, EnsembleFusion

app = Flask(__name__)

SUPPORTED_MODELS: dict[str, LSTMAnomalyDetector] = {
    "default": detector,
}


@app.route("/api/health", methods=["GET"])
def health():
    detector_status = detector.get_boot_status()
    forecaster_status = cost_forecaster.get_boot_status()
    xgb_status = xgb_classifier.get_boot_status()
    ensemble_status = ensemble_engine.status()
    return jsonify({
        "status": "ok" if detector_status["ready"] else "degraded",
        "model_loaded": detector.model is not None,
        "model_ready": detector_status["ready"],
        "boot_status": detector_status,
        "cost_forecast_boot_status": forecaster_status,
        "xgb_status": xgb_status,
        "ensemble_status": ensemble_status,
        "feature_cols": FEATURE_COLS,
    })


@app.route("/api/ready", methods=["GET"])
def ready():
    detector_status = detector.get_boot_status()
    if not detector_status["ready"]:
        return jsonify({
            "status": "not_ready",
            "component": "session-anomaly-detector",
            "boot_status": detector_status,
        }), 503

    return jsonify({
        "status": "ready",
        "component": "session-anomaly-detector",
        "boot_status": detector_status,
    })


@app.route("/api/analyze", methods=["POST"])
@rate_limit
@require_auth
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
    if not mdl.get_boot_status()["ready"]:
        return jsonify({
            "error": "model not ready",
            "boot_status": mdl.get_boot_status(),
        }), 503

    features = compute_features(data)
    try:
        anomaly_score = mdl.predict(features)
    except ModelNotReadyError as err:
        return jsonify({
            "error": "model not ready",
            "reason": str(err),
            "boot_status": mdl.get_boot_status(),
        }), 503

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
@rate_limit
@require_auth_or_key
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
    if not allow_runtime_training():
        return jsonify({"error": "runtime training disabled"}), 403

    model_name = data.get("model", "default")
    if model_name not in SUPPORTED_MODELS:
        mdl = LSTMAnomalyDetector()
        SUPPORTED_MODELS[model_name] = mdl
    else:
        mdl = SUPPORTED_MODELS[model_name]

    try:
        result = mdl.train(sessions)
    except ModelNotReadyError as err:
        return jsonify({"error": str(err)}), 503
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
        "model_ready": detector.get_boot_status()["ready"],
        "boot_status": detector.get_boot_status(),
        "feature_count": len(FEATURE_COLS),
        "sequence_length": 10,
        "architecture": "LSTM(64)-LSTM(32)-Dense(16)-Dense(1)",
        "activation": "sigmoid (output), relu (hidden)",
        "supported_models": list(SUPPORTED_MODELS.keys()),
    })


# ── Cost Forecast routes ──────────────────────────────────────────────
COST_FORECAST_MODELS: dict[str, LSTMTimeSeriesForecaster] = {"default": cost_forecaster}


@app.route("/api/cost-forecast/predict", methods=["POST"])
@rate_limit
@require_auth
def cost_forecast_predict():
    data = request.get_json(silent=True) or {}
    if not data.get("daily_records"):
        return jsonify({"error": "daily_records array required"}), 400
    mdl = COST_FORECAST_MODELS.get(data.get("model", "default"), cost_forecaster)
    if not mdl.get_boot_status()["ready"]:
        return jsonify({
            "error": "forecast model not ready",
            "boot_status": mdl.get_boot_status(),
        }), 503
    features = compute_forecast_features(data)
    try:
        forecast = mdl.predict(features)
    except Exception as err:
        return jsonify({"error": str(err), "boot_status": mdl.get_boot_status()}), 503
    return jsonify({"forecast": forecast, "model": data.get("model", "default")})


@app.route("/api/cost-forecast/train", methods=["POST"])
@require_auth_or_key
def cost_forecast_train():
    data = request.get_json(silent=True) or {}
    series_list = data.get("series", [])
    if not series_list:
        return jsonify({"error": "series array required"}), 400
    if not allow_runtime_training():
        return jsonify({"error": "runtime training disabled"}), 403
    name = data.get("model", "default")
    if name not in COST_FORECAST_MODELS:
        mdl = LSTMTimeSeriesForecaster()
        COST_FORECAST_MODELS[name] = mdl
    else:
        mdl = COST_FORECAST_MODELS[name]
    try:
        return jsonify(mdl.train(series_list))
    except Exception as err:
        return jsonify({"error": str(err)}), 503


@app.route("/api/cost-forecast/info", methods=["GET"])
def cost_forecast_info():
    return jsonify({
        "model_loaded": cost_forecaster.model is not None,
        "model_ready": cost_forecaster.get_boot_status()["ready"],
        "boot_status": cost_forecaster.get_boot_status(),
        "feature_count": len(COST_FEATURE_COLS),
        "sequence_length": 30,
        "architecture": "LSTM(64)-LSTM(32)-Dense(16)-Dense(1)",
        "activation": "linear (output), relu (hidden)",
    })




# ── XGBoost Threat Classifier routes ──────────────────────────────────


@app.route("/api/analyze-xgb", methods=["POST"])
@rate_limit
@require_auth
def analyze_xgb():
    """
    Score a single activity entry with XGBoost ensemble.
    Complements LSTM /api/analyze with static/structural features.

    Input:
      { "activity": { "domain": "...", "method": "POST", ... } }

    Output:
      { "score": 0.12, "prediction": "benign", "label": 0 }
    """
    if not xgb_classifier.ready:
        return jsonify({
            "error": "XGBoost model not ready",
            "status": xgb_classifier.get_boot_status(),
        }), 503

    data = request.get_json(silent=True) or {}
    activity = data.get("activity", data)
    if not activity or not isinstance(activity, dict):
        return jsonify({"error": "activity object required"}), 400

    features = extract_xgb_features(activity)
    try:
        result = xgb_classifier.predict(features)
    except ModelNotReadyError as err:
        return jsonify({"error": str(err)}), 503

    return jsonify(result)


@app.route("/api/train-xgb", methods=["POST"])
@rate_limit
@require_auth_or_key
def train_xgb():
    """
    Train XGBoost on historical activity data with labels.

    Input:
      { "samples": [
          { "domain": "...", "method": "POST", "is_threat": false, ... },
          ...
        ],
        "overwrite": false
      }

    Output:
      { "trained": true, "samples": 42, "accuracy": 0.95, "auc": 0.98, ... }
    """
    data = request.get_json(silent=True) or {}
    samples = data.get("samples", [])
    if not samples:
        return jsonify({"error": "samples array required"}), 400
    if not allow_runtime_training():
        return jsonify({"error": "runtime training disabled"}), 403

    processed = []
    for s in samples:
        if "is_threat" not in s:
            return jsonify({"error": "each sample requires is_threat boolean"}), 400
        feats = extract_xgb_features(s)
        feats["is_threat"] = s["is_threat"]
        processed.append(feats)

    try:
        result = xgb_classifier.train(processed)
    except Exception as err:
        return jsonify({"error": str(err)}), 500

    return jsonify(result)


@app.route("/api/xgb-info", methods=["GET"])
def xgb_info():
    """Return XGBoost model metadata and feature schema."""
    return jsonify({
        "model_loaded": xgb_classifier.model is not None,
        "model_ready": xgb_classifier.ready,
        "status": xgb_classifier.get_boot_status(),
        "categorical_features": [
            "domain_cat", "method", "platform", "routing_mode",
        ],
        "numeric_features": [
            "hour_sin", "hour_cos", "day_sin", "day_cos",
            "is_weekend", "content_len_log", "tls_version_score",
            "threat_history_count", "app_name_known", "port_443",
            "port_80", "previous_blocked",
        ],
        "algorithm": "XGBClassifier (binary:logistic)",
        "hyperparameters": {
            "n_estimators": 100,
            "max_depth": 6,
            "learning_rate": 0.1,
            "scale_pos_weight": 3.0,
        },
    })


@app.route("/api/xgb-metrics", methods=["GET"])
def xgb_metrics():
    """Return XGBoost training metrics."""
    return jsonify(xgb_classifier.get_metrics())


# ── Ensemble Fusion routes ────────────────────────────────────────────


@app.route("/api/analyze-ensemble", methods=["POST"])
@rate_limit
@require_auth
def analyze_ensemble():
    """
    Run a single activity through all three layers: rules → XGBoost → LSTM → fusion.

    Input:
      {
        "activity": { "domain": "...", "method": "POST", "port": 443, ... },
        "sequence": [ ... ]   # optional: LSTM sequence context
      }

    Output:
      {
        "score": 0.32,
        "action": "monitor",
        "rule_score": 0.0,
        "xgb_score": 0.45,
        "lstm_score": 0.15,
        "rule_reasons": [...],
        "contributions": { "rule": 0.0, "xgb": 0.16, "lstm": 0.07 },
        "weights": { "rule": 0.2, "xgb": 0.35, "lstm": 0.45 },
        "top_3_contributors": [["xgb", 0.16], ["lstm", 0.07], ["rule", 0.0]]
      }
    """
    data = request.get_json(silent=True) or {}
    activity = data.get("activity", data)
    if not activity or not isinstance(activity, dict):
        return jsonify({"error": "activity object required"}), 400

    # Layer 1: Rules
    from ensemble import KNOWN_BLOCK_DOMAINS
    domain = str(activity.get("domain", "")).lower()
    if domain in KNOWN_BLOCK_DOMAINS:
        r_score, r_reasons = ensemble_engine.rule_score(activity)
        result = ensemble_engine.fuse(rule_score=r_score, xgb_score=0.0, lstm_score=0.0)
        result["rule_score"] = round(r_score, 4)
        result["xgb_score"] = 0.0
        result["lstm_score"] = 0.0
        result["rule_reasons"] = r_reasons
        return jsonify(result)

    # Layer 2: XGBoost
    xgb_score = 0.0
    if xgb_classifier.ready:
        try:
            xgb_feats = extract_xgb_features(activity)
            xgb_result = xgb_classifier.predict(xgb_feats)
            xgb_score = xgb_result["score"]
        except Exception:
            xgb_score = 0.0

    # Layer 3: LSTM
    lstm_score = 0.0
    if detector.ready:
        try:
            seq = data.get("sequence", [activity])
            features = compute_features(seq[0] if isinstance(seq, list) else seq)
            lstm_score = detector.predict(features)
        except Exception:
            lstm_score = 0.0

    # Meta-Fusion
    result = ensemble_engine.analyze(
        activity=activity,
        xgb_score=xgb_score,
        lstm_score=lstm_score,
    )

    return jsonify(result)


@app.route("/api/ensemble-info", methods=["GET"])
def ensemble_info():
    """Return ensemble fusion configuration and per-model readiness."""
    xgb_status = xgb_classifier.get_boot_status()
    lstm_status = detector.get_boot_status()
    return jsonify({
        "fusion": ensemble_engine.status(),
        "models": {
            "rule": {"ready": True, "patterns": 0, "safe_domains": len(ensemble_engine.KNOWN_SAFE_DOMAINS) if hasattr(ensemble_engine, 'KNOWN_SAFE_DOMAINS') else 0},
            "xgb": xgb_status,
            "lstm": lstm_status,
        },
        "layers": ["rules (fast path)", "xgboost (structural)", "lstm (temporal)", "meta-fusion (weighted avg)"],
    })


@app.route("/api/ensemble-calibrate", methods=["POST"])
@rate_limit
@require_auth_or_key
def ensemble_calibrate():
    """
    Calibrate fusion weights via grid search on labelled samples.

    Input:
      {
        "samples": [
          { "rule_score": 0.0, "xgb_score": 0.1, "lstm_score": 0.05, "is_threat": false },
          ...
        ]
      }

    Output:
      { "calibrated": true, "weights": {...}, "auc": 0.97, "grid_steps": 66 }
    """
    data = request.get_json(silent=True) or {}
    samples = data.get("samples", [])
    if not samples:
        return jsonify({"error": "samples array required"}), 400

    result = ensemble_engine.calibrate(samples)
    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("SESSION_ML_PORT", "8095"))
    app.run(host="0.0.0.0", port=port, debug=False)

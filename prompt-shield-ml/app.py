import os
import json
from flask import Flask, request, jsonify

from model import detector, compute_shield_features, LSTMShieldDetector, FEATURE_COLS

app = Flask(__name__)

SUPPORTED_MODELS: dict[str, LSTMShieldDetector] = {
    "default": detector,
}

CLASS_LABELS = ["allowed", "flagged", "blocked"]


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": detector.model is not None,
        "feature_cols": FEATURE_COLS,
    })


@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "text field required"}), 400

    model_name = data.get("model", "default")
    mdl = SUPPORTED_MODELS.get(model_name, detector)

    features = compute_shield_features(text)
    confidence, class_id = mdl.predict([features])

    return jsonify({
        "score": confidence,
        "class_id": class_id,
        "label": CLASS_LABELS[class_id] if class_id < len(CLASS_LABELS) else "unknown",
        "features": features,
        "model": model_name,
    })


@app.route("/api/train", methods=["POST"])
def train():
    data = request.get_json(silent=True) or {}
    samples = data.get("samples", [])
    if not samples:
        return jsonify({"error": "samples array required"}), 400

    model_name = data.get("model", "default")
    if model_name not in SUPPORTED_MODELS:
        mdl = LSTMShieldDetector()
        SUPPORTED_MODELS[model_name] = mdl
    else:
        mdl = SUPPORTED_MODELS[model_name]

    result = mdl.train(samples)
    return jsonify(result)


@app.route("/api/features", methods=["GET"])
def feature_schema():
    return jsonify({
        "features": FEATURE_COLS,
        "sequence_length": 5,
        "description": "Prompt text features for LSTM injection detection",
    })


@app.route("/api/info", methods=["GET"])
def model_info():
    return jsonify({
        "model_loaded": detector.model is not None,
        "feature_count": len(FEATURE_COLS),
        "sequence_length": 5,
        "architecture": "LSTM(64)-LSTM(32)-Dense(16)-Dense(3)",
        "activation": "softmax (output), relu (hidden)",
        "supported_models": list(SUPPORTED_MODELS.keys()),
        "class_labels": CLASS_LABELS,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PROMPT_SHIELD_ML_PORT", "8097"))
    app.run(host="0.0.0.0", port=port, debug=False)

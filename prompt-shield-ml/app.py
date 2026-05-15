import os
import json
from flask import Flask, request, jsonify

from model import detector, compute_shield_features, ShieldDetector, FEATURE_COLS

app = Flask(__name__)

SUPPORTED_MODELS: dict[str, ShieldDetector] = {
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
        mdl = ShieldDetector()
        SUPPORTED_MODELS[model_name] = mdl
    else:
        mdl = SUPPORTED_MODELS[model_name]

    result = mdl.train(samples)
    return jsonify(result)


@app.route("/api/features", methods=["GET"])
def feature_schema():
    return jsonify({
        "features": FEATURE_COLS,
        "description": "Prompt text features for ML injection detection",
    })


@app.route("/api/info", methods=["GET"])
def model_info():
    return jsonify({
        "model_loaded": detector.model is not None,
        "feature_count": len(FEATURE_COLS),
        "sequence_length": 5,
        "architecture": "Dense(64)-BN-Drop-Dense(32)-Drop-Dense(16)-Dense(3)",
        "activation": "softmax (output), relu (hidden)",
        "supported_models": list(SUPPORTED_MODELS.keys()),
        "class_labels": CLASS_LABELS,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PROMPT_SHIELD_ML_PORT", "8097"))
    tls_cert = os.environ.get("TLS_CERT_FILE", "")
    tls_key = os.environ.get("TLS_KEY_FILE", "")
    if tls_cert and tls_key:
        # Verify files exist before starting
        if os.path.isfile(tls_cert) and os.path.isfile(tls_key):
            print(f"[tls] Starting with TLS (cert={tls_cert})")
            app.run(host="0.0.0.0", port=port, debug=False, ssl_context=(tls_cert, tls_key))
        else:
            print(f"[tls] TLS files not found — falling back to HTTP")
            app.run(host="0.0.0.0", port=port, debug=False)
    else:
        print(f"[boot] Starting ML server on port {port} (HTTP)")
        app.run(host="0.0.0.0", port=port, debug=False)

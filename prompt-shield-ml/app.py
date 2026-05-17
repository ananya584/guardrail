import os
import json
from flask import Flask, request, jsonify

from auth import require_auth, require_auth_or_key, rate_limit
from model import detector, compute_shield_features, ShieldDetector, FEATURE_COLS

# OpenTelemetry auto-instrumentation
if os.environ.get("OTEL_ENABLED") == "true":
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import SERVICE_NAME, Resource

        service_name = os.environ.get("OTEL_SERVICE_NAME", "prompt-shield-ml")
        endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")

        resource = Resource(attributes={SERVICE_NAME: service_name})
        provider = TracerProvider(resource=resource)
        exporter = OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces")
        processor = BatchSpanProcessor(exporter)
        provider.add_span_processor(processor)
        trace.set_tracer_provider(provider)

        print(f"[tracing] OpenTelemetry initialized for {service_name} → {endpoint}")
    except ImportError:
        print("[tracing] opentelemetry packages not installed — skipping OTEL init")
    except Exception as e:
        print(f"[tracing] OTEL init failed: {e}")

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
@rate_limit
@require_auth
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
@rate_limit
@require_auth_or_key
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


@app.route("/api/feedback", methods=["POST"])
@require_auth_or_key
def feedback():
    """Continuous learning endpoint. Accepts feedback from the scanner feedback loop."""
    data = request.get_json(silent=True) or {}
    feedback_entries = data.get("entries", [])
    if not feedback_entries:
        return jsonify({"error": "entries array required"}), 400

    model_name = data.get("model", "default")
    mdl = SUPPORTED_MODELS.get(model_name, detector)

    converted = []
    for entry in feedback_entries:
        content = entry.get("content", "")
        correct_label = entry.get("correctLabel", "allow")
        findings = entry.get("findings", [])

        features = compute_shield_features(content)
        class_id = 2 if correct_label == "block" else (1 if correct_label == "flag" else 0)
        converted.append({
            "events": [features],
            "class_id": class_id,
            "findings": findings,
            "correctLabel": correct_label,
        })

    if not converted:
        return jsonify({"trained": False, "reason": "no convertible entries"}), 400

    result = mdl.train(converted)

    feedback_file = os.environ.get("ML_FEEDBACK_FILE", "/app/ml_feedback.jsonl")
    try:
        os.makedirs(os.path.dirname(feedback_file) or ".", exist_ok=True)
        with open(feedback_file, "a") as f:
            for entry in converted:
                f.write(json.dumps({"timestamp": __import__("datetime").datetime.utcnow().isoformat(), **entry}) + "\n")
    except OSError as e:
        return jsonify({**result, "feedback_saved": False, "error": str(e)})

    return jsonify({**result, "feedback_saved": True, "converted_samples": len(converted)})


@app.route("/api/feedback/stats", methods=["GET"])
def feedback_stats():
    """Return current feedback statistics."""
    feedback_file = os.environ.get("ML_FEEDBACK_FILE", "/app/ml_feedback.jsonl")
    total = 0
    try:
        with open(feedback_file) as f:
            total = sum(1 for _ in f)
    except (OSError, FileNotFoundError):
        pass
    return jsonify({
        "total_feedback_entries": total,
        "model_loaded": detector.model is not None,
    })


@app.route("/api/info", methods=["GET"])
def model_info():
    return jsonify({
        "model_loaded": detector.model is not None,
        "feature_count": len(FEATURE_COLS),
        "features_description": "17 engineered features + 4 embedding-based features",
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

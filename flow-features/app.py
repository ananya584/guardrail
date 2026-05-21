import os
import json
from flask import Flask, request, jsonify

from features import extract_flow_features, FLOW_FEATURE_COLS, SEQUENCE_LENGTH

app = Flask(__name__)


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "feature_count": len(FLOW_FEATURE_COLS),
        "sequence_length": SEQUENCE_LENGTH,
    })


@app.route("/api/extract", methods=["POST"])
def extract():
    """
    Extract network-flow features from raw proxy session events.

    Input:
      {
        "events": [
          {
            "requestBytes": 1234,
            "responseBytes": 5678,
            "timestamp": "2026-05-20T10:00:00.000Z",
            "tlsVersion": "1.3",
            "sni": "api.openai.com",
            "dnsQueries": [...],
            "domain": "api.openai.com",
            "appName": "ChatGPT",
            "method": "POST",
            "port": 443,
            "userAgent": "..."
          }
        ]
      }

    Output:
      {
        "features": [ { ... feature vector ... } ],
        "feature_names": [ ... ],
        "count": 1
      }
    """
    data = request.get_json(silent=True) or {}
    events = data.get("events", [])
    if not events:
        return jsonify({"error": "events array required"}), 400

    features = extract_flow_features(data)
    return jsonify({
        "features": features,
        "feature_names": FLOW_FEATURE_COLS,
        "count": len(features),
    })


@app.route("/api/schema", methods=["GET"])
def schema():
    """Return the feature schema for reference."""
    return jsonify({
        "features": FLOW_FEATURE_COLS,
        "count": len(FLOW_FEATURE_COLS),
        "sequence_length": SEQUENCE_LENGTH,
        "description": "Network-flow features extracted from proxy session data for threat detection ensemble",
    })


if __name__ == "__main__":
    port = int(os.environ.get("FLOW_FEATURES_PORT", "8098"))
    app.run(host="0.0.0.0", port=port, debug=False)

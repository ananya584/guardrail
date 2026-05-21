"""
Distribution drift detection using Jensen-Shannon divergence.
Monitors per-feature distribution shifts between a reference window
and the current sliding window of data, alerting when divergence
exceeds configurable thresholds.
"""

import json
import math
import os
from typing import Any

DRIFT_DIR = os.path.join(os.path.dirname(__file__), "drift")
REFERENCE_PATH = os.path.join(DRIFT_DIR, "reference_distributions.json")
CURRENT_PATH = os.path.join(DRIFT_DIR, "current_distributions.json")
DRIFT_METRICS_PATH = os.path.join(DRIFT_DIR, "drift_metrics.json")

DRIFT_THRESHOLD = 0.10  # JS divergence threshold per feature
ALERT_THRESHOLD = 0.20  # overall aggregate drift alert threshold
NUM_BINS = 20

MONITORED_FEATURES = [
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "content_len_log",
    "tls_version_score",
    "threat_history_count",
    "app_name_known",
    "port_443",
    "port_80",
]


def _ensure_dir() -> None:
    os.makedirs(DRIFT_DIR, exist_ok=True)


def _js_divergence(p: list[float], q: list[float]) -> float:
    """Jensen-Shannon divergence between two discrete probability distributions."""
    if len(p) != len(q) or len(p) == 0:
        return 0.0
    n = len(p)
    m = [(p[i] + q[i]) / 2.0 for i in range(n)]
    kl_pm = sum(p[i] * math.log2(p[i] / m[i]) for i in range(n) if p[i] > 0 and m[i] > 0)
    kl_qm = sum(q[i] * math.log2(q[i] / m[i]) for i in range(n) if q[i] > 0 and m[i] > 0)
    return round((kl_pm + kl_qm) / 2.0, 6)


def _histogram(values: list[float], bins: int = NUM_BINS) -> list[float]:
    if not values:
        return [0.0] * bins
    min_v, max_v = min(values), max(values)
    if max_v == min_v:
        hist = [0.0] * bins
        hist[0] = 1.0
        return hist
    bucket_size = (max_v - min_v) / bins
    hist = [0.0] * bins
    for v in values:
        idx = min(int((v - min_v) / bucket_size), bins - 1)
        hist[idx] += 1.0
    total = sum(hist)
    if total > 0:
        hist = [h / total for h in hist]
    return hist


def build_reference_distribution(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute reference histograms from a baseline dataset."""
    _ensure_dir()
    ref: dict[str, Any] = {"samples": len(samples), "features": {}}
    for feat in MONITORED_FEATURES:
        values = [
            float(s.get(feat, 0))
            for s in samples
            if isinstance(s.get(feat), (int, float))
        ]
        ref["features"][feat] = {
            "histogram": _histogram(values),
            "min": min(values) if values else 0.0,
            "max": max(values) if values else 0.0,
            "mean": sum(values) / len(values) if values else 0.0,
            "std": (
                math.sqrt(sum((v - sum(values) / len(values)) ** 2 for v in values) / len(values))
                if values else 0.0
            ),
        }
    with open(REFERENCE_PATH, "w") as f:
        json.dump(ref, f, indent=2)
    return ref


def update_current_distribution(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Update the current sliding window distribution."""
    _ensure_dir()
    curr: dict[str, Any] = {"samples": len(samples), "features": {}}
    for feat in MONITORED_FEATURES:
        values = [
            float(s.get(feat, 0))
            for s in samples
            if isinstance(s.get(feat), (int, float))
        ]
        curr["features"][feat] = {
            "histogram": _histogram(values),
            "min": min(values) if values else 0.0,
            "max": max(values) if values else 0.0,
            "mean": sum(values) / len(values) if values else 0.0,
            "std": (
                math.sqrt(sum((v - sum(values) / len(values)) ** 2 for v in values) / len(values))
                if values else 0.0
            ),
        }
    with open(CURRENT_PATH, "w") as f:
        json.dump(curr, f, indent=2)
    return curr


def compute_drift() -> dict[str, Any]:
    """Compare current vs reference distributions and compute JS divergence per feature."""
    if not os.path.exists(REFERENCE_PATH) or not os.path.exists(CURRENT_PATH):
        return {"drift_detected": False, "error": "reference or current distributions not found"}

    with open(REFERENCE_PATH) as f:
        ref = json.load(f)
    with open(CURRENT_PATH) as f:
        curr = json.load(f)

    per_feature: dict[str, Any] = {}
    drifted_features: list[str] = []

    for feat in MONITORED_FEATURES:
        ref_hist = ref.get("features", {}).get(feat, {}).get("histogram", [])
        curr_hist = curr.get("features", {}).get(feat, {}).get("histogram", [])
        if not ref_hist or not curr_hist:
            per_feature[feat] = {"js_divergence": 0.0, "drifted": False}
            continue
        jsd = _js_divergence(ref_hist, curr_hist)
        drifted = jsd > DRIFT_THRESHOLD
        if drifted:
            drifted_features.append(feat)
        per_feature[feat] = {
            "js_divergence": jsd,
            "drifted": drifted,
            "ref_mean": ref.get("features", {}).get(feat, {}).get("mean", 0),
            "curr_mean": curr.get("features", {}).get(feat, {}).get("mean", 0),
            "ref_std": ref.get("features", {}).get(feat, {}).get("std", 0),
            "curr_std": curr.get("features", {}).get(feat, {}).get("std", 0),
        }

    avg_jsd = sum(v["js_divergence"] for v in per_feature.values()) / len(per_feature) if per_feature else 0.0
    drift_detected = len(drifted_features) > 0 or avg_jsd > ALERT_THRESHOLD

    result: dict[str, Any] = {
        "drift_detected": drift_detected,
        "avg_js_divergence": round(avg_jsd, 6),
        "drifted_features": drifted_features,
        "drifted_count": len(drifted_features),
        "monitored_features": len(MONITORED_FEATURES),
        "reference_samples": ref.get("samples", 0),
        "current_samples": curr.get("samples", 0),
        "per_feature": per_feature,
        "thresholds": {
            "per_feature": DRIFT_THRESHOLD,
            "aggregate_alert": ALERT_THRESHOLD,
        },
    }

    with open(DRIFT_METRICS_PATH, "w") as f:
        json.dump(result, f, indent=2)

    return result


def get_drift_status() -> dict[str, Any]:
    if os.path.exists(DRIFT_METRICS_PATH):
        with open(DRIFT_METRICS_PATH) as f:
            return json.load(f)
    return {"drift_detected": False, "error": "no drift metrics computed yet"}

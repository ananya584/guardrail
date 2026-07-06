"""
XGBoost-based threat classifier for mobile traffic.
Predicts threat probability from static/structural features: domain category,
port, app metadata, timing, and device characteristics.

Complements the LSTM anomaly detector by scoring individual events
(rather than sequences) using tree-based ensemble learning.
"""

import json
import math
import os
import pickle
from typing import Any
import hashlib
import hmac

MODEL_PATH = os.path.join(os.path.dirname(__file__), "xgb_model.pkl")
CHECKSUM_PATH = os.path.join(os.path.dirname(__file__), "xgb_model.sha256")
FEATURES_PATH = os.path.join(os.path.dirname(__file__), "xgb_features.json")
METRICS_PATH = os.path.join(os.path.dirname(__file__), "xgb_metrics.json")

CATEGORICAL_FEATURES = [
    "domain_cat",
    "method",
    "platform",
    "routing_mode",
]

NUMERIC_FEATURES = [
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_weekend",
    "content_len_log",
    "tls_version_score",
    "threat_history_count",
    "app_name_known",
    "port_443",
    "port_80",
    "previous_blocked",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    s = s.lower()
    length = len(s)
    freq: dict[str, int] = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    entropy = 0.0
    for count in freq.values():
        p = count / length
        if p > 0:
            entropy -= p * math.log2(p)
    return round(entropy, 4)


class XGBThreatClassifier:
    def __init__(self) -> None:
        self.model: Any = None
        self.label_encoders: dict[str, dict[str, int]] = {}
        self.ready = False
        self.ready_reason = "model not initialized"
        self._cached_metrics: dict[str, Any] = {}
        self._feature_count = 0

    def _build_model(self) -> None:
        from xgboost import XGBClassifier

        self.model = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="auc",
            scale_pos_weight=3.0,
            random_state=42,
            verbosity=0,
        )
        self.ready = True
        self.ready_reason = "model graph initialized"

    def _encode_categorical(self, value: str, feature: str) -> list[float]:
        encoder = self.label_encoders.get(feature, {})
        idx = encoder.get(value, encoder.get("__unknown__", 0))
        n_cats = len(encoder)
        vec = [0.0] * n_cats
        if 0 <= idx < n_cats:
            vec[idx] = 1.0
        return vec

    def _feature_vector(self, features: dict[str, Any]) -> list[float]:
        vec: list[float] = []

        for cat_feat in CATEGORICAL_FEATURES:
            val = str(features.get(cat_feat, "unknown"))
            vec.extend(self._encode_categorical(val, cat_feat))

        is_weekend = 1.0 if features.get("is_weekend", False) else 0.0
        content_len = max(float(features.get("content_len", 0)), 1)
        content_len_log = math.log10(content_len)
        tls_score = float(features.get("tls_version_score", 1.0))

        vec.extend([
            float(features.get("hour_sin", 0)),
            float(features.get("hour_cos", 0)),
            float(features.get("day_sin", 0)),
            float(features.get("day_cos", 0)),
            is_weekend,
            content_len_log,
            tls_score,
            float(features.get("threat_history_count", 0)),
            1.0 if features.get("app_name_known", False) else 0.0,
            1.0 if features.get("port", 0) == 443 else 0.0,
            1.0 if features.get("port", 0) == 80 else 0.0,
            1.0 if features.get("previous_blocked", False) else 0.0,
        ])

        return vec

    def predict(self, features: dict[str, Any]) -> dict[str, Any]:
        if self.model is None or not self.ready:
            from model import ModelNotReadyError
            raise ModelNotReadyError(self.ready_reason)

        x = self._feature_vector(features)
        import numpy as np
        X = np.array([x], dtype=np.float32)

        proba = float(self.model.predict_proba(X)[0, 1])
        label = int(self.model.predict(X)[0])

        return {
            "score": round(proba, 4),
            "prediction": "threat" if label == 1 else "benign",
            "label": label,
        }

    def _compute_sha256(self, file_path: str) -> str:
        """
        Compute the SHA-256 checksum of a file.
        """
        sha256 = hashlib.sha256()

        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)

        return sha256.hexdigest()
    
    def _write_checksum(self) -> None:
        """
        Generate and save the SHA-256 checksum
        for the current model artifact.
        """
        checksum = self._compute_sha256(MODEL_PATH)

        with open(CHECKSUM_PATH, "w") as f:
            f.write(checksum)

    def _verify_checksum(self) -> bool:
        """
        Verify that the model artifact matches
        the expected SHA-256 checksum.
        """
        if not os.path.exists(CHECKSUM_PATH):
            raise FileNotFoundError(
                "Checksum file not found."
            )

        with open(CHECKSUM_PATH, "r") as f:
            expected = f.read().strip()

        actual = self._compute_sha256(MODEL_PATH)

        return hmac.compare_digest(actual, expected)

    def train(self, data: list[dict[str, Any]]) -> dict[str, float]:
        from xgboost import XGBClassifier
        import numpy as np

        if self.model is None:
            self._build_model()

        if len(data) < 10:
            return {"trained": False, "samples": 0, "error": "insufficient data"}

        # Build label encoders from training data
        for cat_feat in CATEGORICAL_FEATURES:
            values = sorted(set(
                str(sample.get(cat_feat, "unknown")) for sample in data
            ))
            if "__unknown__" not in values:
                values.append("__unknown__")
            self.label_encoders[cat_feat] = {
                v: i for i, v in enumerate(values)
            }

        # Extract feature vectors and labels
        X_list: list[list[float]] = []
        y_list: list[int] = []

        for sample in data:
            vec = self._feature_vector(sample)
            X_list.append(vec)
            y_list.append(1 if sample.get("is_threat", False) else 0)

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.int32)

        self.model.fit(X, y)

        # Save artifacts
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({
                "model": self.model,
                "label_encoders": self.label_encoders,
            }, f)

        self._write_checksum()

        with open(FEATURES_PATH, "w") as f:
            json.dump({
                "categorical_features": CATEGORICAL_FEATURES,
                "numeric_features": NUMERIC_FEATURES,
                "label_encoders": self.label_encoders,
                "total_features": self._feature_count,
            }, f, indent=2)

        # Compute metrics
        from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
        y_pred = self.model.predict(X)
        y_proba = self.model.predict_proba(X)[:, 1]

        metrics = {
            "trained": True,
            "samples": len(data),
            "accuracy": round(float(accuracy_score(y, y_pred)), 4),
            "auc": round(float(roc_auc_score(y, y_proba)), 4) if len(set(y)) > 1 else 0.0,
            "precision": round(float(precision_score(y, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y, y_pred, zero_division=0)), 4),
        }

        with open(METRICS_PATH, "w") as f:
            json.dump(metrics, f, indent=2)
        self._cached_metrics = metrics
        self.ready = True
        self.ready_reason = "trained model ready"
        return metrics

    def load(self) -> bool:
        if os.path.exists(MODEL_PATH):
            try:
                if not self._verify_checksum():
                    raise ValueError(
                        "Model integrity check failed. "
                        "SHA-256 checksum mismatch."
                    )
                with open(MODEL_PATH, "rb") as f:
                    artifacts = pickle.load(f)
                self.model = artifacts["model"]
                self.label_encoders = artifacts["label_encoders"]
                if os.path.exists(METRICS_PATH):
                    with open(METRICS_PATH) as f:
                        self._cached_metrics = json.load(f)
                self.ready = True
                self.ready_reason = "loaded model artifacts"
                return True
            except Exception as exc:
                self.ready = False
                self.ready_reason = f"load failed: {exc}"
                return False
        self.ready = False
        self.ready_reason = "model artifacts not found"
        return False

    def get_metrics(self) -> dict[str, Any]:
        return self._cached_metrics or {
            "trained": False,
            "samples": 0,
        }

    def get_boot_status(self) -> dict[str, Any]:
        return {
            "ready": self.ready and self.model is not None,
            "reason": self.ready_reason,
            "artifacts_present": os.path.exists(MODEL_PATH),
        }


def extract_xgb_features(activity_entry: dict[str, Any]) -> dict[str, Any]:
    """Convert a raw activity entry into feature dict for XGBoost prediction."""
    import datetime
    now = datetime.datetime.now()

    domain = activity_entry.get("domain", "") or ""
    domain_cat = "unknown"
    ai_service = activity_entry.get("aiService", "") or ""
    if ai_service:
        domain_cat = ai_service
    elif domain:
        domain_cat = _shannon_entropy(domain)

    ts_str = activity_entry.get("detectedAt", "")
    if ts_str:
        try:
            ts = datetime.datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            ts = now
    else:
        ts = now

    port = activity_entry.get("port", 443 if activity_entry.get("method") == "HTTPS" else 80)

    return {
        "domain_cat": domain_cat,
        "method": str(activity_entry.get("method", "GET")),
        "platform": str(activity_entry.get("platform", "unknown")),
        "routing_mode": str(activity_entry.get("routingMode", "split_cidr")),
        "hour_sin": math.sin(2 * math.pi * ts.hour / 24),
        "hour_cos": math.cos(2 * math.pi * ts.hour / 24),
        "day_sin": math.sin(2 * math.pi * ts.weekday() / 7),
        "day_cos": math.cos(2 * math.pi * ts.weekday() / 7),
        "is_weekend": ts.weekday() >= 5,
        "content_len": activity_entry.get("contentLen", 0),
        "tls_version_score": float(activity_entry.get("tls_version_score", 1.0)),
        "threat_history_count": int(activity_entry.get("threat_count", 0)),
        "app_name_known": bool(activity_entry.get("appName")),
        "port": port,
        "previous_blocked": False,
    }


SEED_SAMPLES = [
    # Benign samples (0)
    {"domain_cat": "openai", "method": "POST", "platform": "ios", "routing_mode": "split_cidr", "hour_sin": 0.0, "hour_cos": 1.0, "day_sin": 0.0, "day_cos": 1.0, "is_weekend": False, "content_len": 500, "tls_version_score": 1.0, "threat_history_count": 0, "app_name_known": True, "port": 443, "previous_blocked": False, "is_threat": False},
    {"domain_cat": "anthropic", "method": "POST", "platform": "ios", "routing_mode": "split_cidr", "hour_sin": 0.3, "hour_cos": 0.95, "day_sin": 0.2, "day_cos": 0.98, "is_weekend": False, "content_len": 1200, "tls_version_score": 1.0, "threat_history_count": 0, "app_name_known": True, "port": 443, "previous_blocked": False, "is_threat": False},
    {"domain_cat": "google", "method": "POST", "platform": "android", "routing_mode": "split_cidr", "hour_sin": 0.7, "hour_cos": 0.71, "day_sin": 0.5, "day_cos": 0.87, "is_weekend": False, "content_len": 800, "tls_version_score": 1.0, "threat_history_count": 0, "app_name_known": True, "port": 443, "previous_blocked": False, "is_threat": False},
    {"domain_cat": "openai", "method": "GET", "platform": "android", "routing_mode": "full_tunnel", "hour_sin": 0.9, "hour_cos": 0.44, "day_sin": 0.9, "day_cos": 0.44, "is_weekend": True, "content_len": 200, "tls_version_score": 0.9, "threat_history_count": 0, "app_name_known": False, "port": 80, "previous_blocked": False, "is_threat": False},
    {"domain_cat": "perplexity", "method": "POST", "platform": "ios", "routing_mode": "ai_only", "hour_sin": 0.5, "hour_cos": 0.87, "day_sin": 0.0, "day_cos": 1.0, "is_weekend": False, "content_len": 300, "tls_version_score": 1.0, "threat_history_count": 0, "app_name_known": True, "port": 443, "previous_blocked": False, "is_threat": False},
    {"domain_cat": "openai", "method": "POST", "platform": "android", "routing_mode": "managed_apps", "hour_sin": 0.1, "hour_cos": 0.99, "day_sin": 0.0, "day_cos": 1.0, "is_weekend": True, "content_len": 1500, "tls_version_score": 1.0, "threat_history_count": 1, "app_name_known": True, "port": 443, "previous_blocked": False, "is_threat": False},
    {"domain_cat": "google", "method": "GET", "platform": "ios", "routing_mode": "split_cidr", "hour_sin": 0.8, "hour_cos": 0.6, "day_sin": 0.3, "day_cos": 0.96, "is_weekend": False, "content_len": 100, "tls_version_score": 1.0, "threat_history_count": 0, "app_name_known": True, "port": 443, "previous_blocked": False, "is_threat": False},
    {"domain_cat": "mistral", "method": "POST", "platform": "android", "routing_mode": "split_cidr", "hour_sin": 0.2, "hour_cos": 0.98, "day_sin": 0.1, "day_cos": 0.99, "is_weekend": False, "content_len": 600, "tls_version_score": 0.9, "threat_history_count": 0, "app_name_known": True, "port": 443, "previous_blocked": False, "is_threat": False},
    # Threat samples (1)
    {"domain_cat": "unknown", "method": "POST", "platform": "android", "routing_mode": "full_tunnel", "hour_sin": 0.5, "hour_cos": 0.87, "day_sin": 0.0, "day_cos": 1.0, "is_weekend": False, "content_len": 5000, "tls_version_score": 0.5, "threat_history_count": 5, "app_name_known": False, "port": 443, "previous_blocked": True, "is_threat": True},
    {"domain_cat": "unknown", "method": "GET", "platform": "ios", "routing_mode": "full_tunnel", "hour_sin": 0.1, "hour_cos": 0.99, "day_sin": 0.9, "day_cos": 0.44, "is_weekend": True, "content_len": 10000, "tls_version_score": 0.3, "threat_history_count": 10, "app_name_known": False, "port": 80, "previous_blocked": True, "is_threat": True},
    {"domain_cat": "unknown", "method": "POST", "platform": "unknown", "routing_mode": "full_tunnel", "hour_sin": 0.8, "hour_cos": 0.6, "day_sin": 0.5, "day_cos": 0.87, "is_weekend": True, "content_len": 20000, "tls_version_score": 0.4, "threat_history_count": 8, "app_name_known": False, "port": 443, "previous_blocked": True, "is_threat": True},
    {"domain_cat": "openai", "method": "POST", "platform": "android", "routing_mode": "full_tunnel", "hour_sin": 0.0, "hour_cos": 1.0, "day_sin": 0.0, "day_cos": 1.0, "is_weekend": False, "content_len": 30000, "tls_version_score": 0.6, "threat_history_count": 15, "app_name_known": False, "port": 443, "previous_blocked": True, "is_threat": True},
]


def initialize_xgb_classifier() -> XGBThreatClassifier:
    classifier = XGBThreatClassifier()
    if classifier.load():
        return classifier

    from model import allow_seed_bootstrap
    if allow_seed_bootstrap():
        print("No pre-trained XGBoost model found. Training on seed data...")
        try:
            result = classifier.train(SEED_SAMPLES)
        except Exception as exc:
            classifier.ready = False
            classifier.ready_reason = f"seed bootstrap failed: {exc}"
            return classifier
        print(f"XGBoost seed training complete: {json.dumps(result, indent=2)}")
        return classifier

    classifier.ready = False
    classifier.ready_reason = "model artifacts missing; seed bootstrap disabled"
    return classifier


classifier = initialize_xgb_classifier()

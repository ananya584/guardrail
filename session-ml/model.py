"""
LSTM-based behavioral anomaly detection for user sessions.
Trains on session feature vectors and scores new sessions for anomaly probability.
"""

import json
import os
from typing import Any

MODEL_PATH = os.path.join(os.path.dirname(__file__), "lstm_model.keras")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "feature_scaler.json")
METRICS_PATH = os.path.join(os.path.dirname(__file__), "training_metrics.json")

FEATURE_COLS = [
    "request_rate",           # requests per minute
    "page_diversity",         # unique pages visited
    "action_frequency",       # actions per minute
    "hour_of_day_sin",        # circular encoded login hour (sin component)
    "hour_of_day_cos",        # circular encoded login hour (cos component)
    "day_of_week_sin",        # circular encoded day of week (sin component)
    "day_of_week_cos",        # circular encoded day of week (cos component)
    "duration_min",
    "geo_velocity_kmh",       # impossible travel: km between last known IP and current / hours
    "is_vpn",
    "is_new_ip",
    "mfa_status",
    "error_rate",             # api_request vs api_error ratio
    "concurrent_sessions",    # other active sessions for same user
    "risk_score_prev",        # previous risk score
    "tls_version_score",
    "keystroke_pause_ms",     # approximated from event gaps
]

SEQUENCE_LENGTH = 10  # number of time steps per prediction

PRODUCTION_ENV_NAMES = {"prod", "production"}


def resolve_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def session_ml_runtime_env() -> str:
    return os.environ.get("SESSION_ML_RUNTIME_ENV", os.environ.get("APP_ENV", "development")).strip().lower()


def is_production_runtime() -> bool:
    return session_ml_runtime_env() in PRODUCTION_ENV_NAMES


def allow_seed_bootstrap() -> bool:
    return resolve_bool_env("SESSION_ML_ALLOW_SEED_BOOTSTRAP", not is_production_runtime())


def allow_runtime_training() -> bool:
    return resolve_bool_env("SESSION_ML_ALLOW_RUNTIME_TRAINING", not is_production_runtime())


def skip_tensorflow_build() -> bool:
    return resolve_bool_env("SESSION_ML_SKIP_TF_BUILD", False)


class ModelNotReadyError(RuntimeError):
    pass


def np_module() -> Any:
    import numpy as np
    return np


class LSTMAnomalyDetector:
    def __init__(self, *, build_model: bool = True) -> None:
        self.model: Any = None
        self.scaler: dict[str, Any] = {}
        self._cached_metrics: dict[str, Any] = {}
        self.ready = False
        self.ready_reason = "model not initialized"
        if build_model and not skip_tensorflow_build():
            self._build_model()
            self.ready_reason = "model graph initialized"
        elif skip_tensorflow_build():
            self.ready_reason = "tensorflow build skipped by environment"

    def _build_model(self) -> None:
        import tensorflow as tf
        from tensorflow import keras

        model = keras.Sequential([
            keras.layers.Input(shape=(SEQUENCE_LENGTH, len(FEATURE_COLS))),
            keras.layers.LSTM(64, return_sequences=True, dropout=0.2),
            keras.layers.LSTM(32, dropout=0.2),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dropout(0.15),
            keras.layers.Dense(1, activation="sigmoid"),
        ])
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="binary_crossentropy",
            metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
        )
        self.model = model
        self.ready = True

    def preprocess(self, features: list[dict[str, float]]) -> Any:
        np = np_module()
        df = np.array([[f.get(c, 0.0) for c in FEATURE_COLS] for f in features])
        if self.scaler.get("mean"):
            mean = np.array(self.scaler["mean"])
            std = np.array(self.scaler["std"])
            std[std == 0] = 1.0
            df = (df - mean) / std
        if len(df) < SEQUENCE_LENGTH:
            pad = np.zeros((SEQUENCE_LENGTH - len(df), len(FEATURE_COLS)))
            df = np.vstack([pad, df])
        return df[-SEQUENCE_LENGTH:].reshape(1, SEQUENCE_LENGTH, len(FEATURE_COLS))

    def predict(self, features: list[dict[str, float]]) -> float:
        if self.model is None or not self.ready:
            raise ModelNotReadyError(self.ready_reason)
        X = self.preprocess(features)
        prob = float(self.model.predict(X, verbose=0)[0][0])
        return round(prob, 4)

    def train(self, data: list[dict[str, Any]]) -> dict[str, float]:
        import tensorflow as tf
        np = np_module()

        if self.model is None:
            if skip_tensorflow_build():
                raise ModelNotReadyError("tensorflow build skipped; cannot train model")
            self._build_model()

        sequences = []
        labels = []
        for session in data:
            events = session.get("events", [])
            if len(events) < SEQUENCE_LENGTH:
                continue
            for i in range(len(events) - SEQUENCE_LENGTH + 1):
                seq = events[i:i + SEQUENCE_LENGTH]
                vectors = [
                    [e.get(c, 0.0) for c in FEATURE_COLS] for e in seq
                ]
                sequences.append(vectors)
                labels.append(1.0 if session.get("is_anomaly", False) else 0.0)

        if not sequences:
            return {"trained": False, "samples": 0}

        X = np.array(sequences, dtype=np.float32)
        y = np.array(labels, dtype=np.float32)

        mean = X.mean(axis=(0, 1)).tolist()
        std = X.std(axis=(0, 1)).tolist()
        self.scaler = {"mean": mean, "std": std}
        with open(SCALER_PATH, "w") as f:
            json.dump(self.scaler, f)

        X_norm = (X - np.array(mean)) / (np.array(std) + 1e-8)

        history = self.model.fit(
            X_norm, y,
            epochs=20,
            batch_size=32,
            validation_split=0.2,
            verbose=0,
        )

        self.model.save(MODEL_PATH)
        val_acc = float(history.history["val_accuracy"][-1]) if history.history.get("val_accuracy") else 0
        val_auc = float(history.history.get("val_auc", [0])[-1]) if history.history.get("val_auc") else 0
        import datetime as dt
        metrics = {
            "trained": True,
            "samples": len(sequences),
            "epochs": 20,
            "val_accuracy": round(val_acc, 4),
            "val_auc": round(val_auc, 4),
            "trained_at": dt.datetime.utcnow().isoformat() + "Z",
        }
        with open(METRICS_PATH, "w") as f:
            json.dump(metrics, f)
        self._cached_metrics = metrics
        self.ready = True
        self.ready_reason = "trained model ready"
        return metrics

    def load(self) -> bool:
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            if skip_tensorflow_build():
                self.ready = False
                self.ready_reason = "tensorflow build skipped; unable to load model artifacts"
                return False
            import tensorflow as tf
            self.model = tf.keras.models.load_model(MODEL_PATH)
            with open(SCALER_PATH) as f:
                self.scaler = json.load(f)
            if os.path.exists(METRICS_PATH):
                with open(METRICS_PATH) as f:
                    self._cached_metrics = json.load(f)
            self.ready = True
            self.ready_reason = "loaded model artifacts"
            return True
        self.ready = False
        self.ready_reason = "model artifacts not found"
        return False

    def get_metrics(self) -> dict[str, Any]:
        return self._cached_metrics or {
            "trained": False,
            "samples": 0,
            "epochs": 0,
            "val_accuracy": 0,
            "val_auc": 0,
        }

    def get_boot_status(self) -> dict[str, Any]:
        return {
            "ready": self.ready and self.model is not None,
            "reason": self.ready_reason,
            "runtime_env": session_ml_runtime_env(),
            "seed_bootstrap_allowed": allow_seed_bootstrap(),
            "runtime_training_allowed": allow_runtime_training(),
            "artifacts_present": os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH),
        }


def compute_features(session_data: dict) -> list[dict[str, float]]:
    """
    Convert a raw session dict into a list of sequential feature vectors.
    Each entry in the list represents a time-slice of session behavior.

    Session data includes: request_count, duration_min, pages_visited,
    recent_actions, ip, is_vpn, mfa_verified, risk_score, etc.
    """
    request_count = session_data.get("request_count", 0)
    duration_min = max(session_data.get("duration_min", 1), 1)
    pages = session_data.get("pages_visited", []) or []
    actions = session_data.get("recent_actions", []) or []

    np = np_module()
    request_rate = request_count / duration_min
    page_diversity = len(set(pages))
    action_frequency = len(actions) / duration_min if duration_min > 0 else 0

    import datetime
    now = datetime.datetime.now()
    hour_sin = np.sin(2 * np.pi * now.hour / 24)
    hour_cos = np.cos(2 * np.pi * now.hour / 24)
    day_sin = np.sin(2 * np.pi * now.weekday() / 7)
    day_cos = np.cos(2 * np.pi * now.weekday() / 7)

    error_rate = 0.0
    if actions:
        errors = sum(1 for a in actions if isinstance(a, dict) and a.get("eventType") == "api_error")
        error_rate = errors / len(actions)

    return [{
        "request_rate": request_rate,
        "page_diversity": page_diversity,
        "action_frequency": action_frequency,
        "hour_of_day_sin": hour_sin,
        "hour_of_day_cos": hour_cos,
        "day_of_week_sin": day_sin,
        "day_of_week_cos": day_cos,
        "duration_min": duration_min,
        "geo_velocity_kmh": float(session_data.get("geo_velocity_kmh", 0.0)),
        "is_vpn": 1.0 if session_data.get("is_vpn") else 0.0,
        "is_new_ip": 1.0 if session_data.get("is_new_ip") else 0.0,
        "mfa_status": 1.0 if session_data.get("mfa_verified") else 0.0,
        "error_rate": error_rate,
        "concurrent_sessions": float(session_data.get("concurrent_sessions", 0)),
        "risk_score_prev": float(session_data.get("risk_score", 0)),
        "tls_version_score": float(session_data.get("tls_version_score", 1.0)),
        "keystroke_pause_ms": float(session_data.get("keystroke_pause_ms", 0)),
    }]


SEED_SESSIONS = [
    {"events": [{"request_rate": 0.5, "page_diversity": 0.3, "action_frequency": 0.2, "hour_of_day_sin": 0.0, "hour_of_day_cos": 1.0, "day_of_week_sin": 0.0, "day_of_week_cos": 1.0, "duration_min": 10, "geo_velocity_kmh": 0, "is_vpn": 0, "is_new_ip": 0, "mfa_status": 1, "error_rate": 0, "concurrent_sessions": 1, "risk_score_prev": 0, "tls_version_score": 1.0, "keystroke_pause_ms": 100}], "is_anomaly": False},
    {"events": [{"request_rate": 0.6, "page_diversity": 0.4, "action_frequency": 0.3, "hour_of_day_sin": 0.3, "hour_of_day_cos": 0.95, "day_of_week_sin": 0.0, "day_of_week_cos": 1.0, "duration_min": 15, "geo_velocity_kmh": 0, "is_vpn": 0, "is_new_ip": 0, "mfa_status": 1, "error_rate": 0, "concurrent_sessions": 1, "risk_score_prev": 0, "tls_version_score": 1.0, "keystroke_pause_ms": 120}], "is_anomaly": False},
    {"events": [{"request_rate": 0.8, "page_diversity": 0.6, "action_frequency": 0.5, "hour_of_day_sin": 0.7, "hour_of_day_cos": 0.71, "day_of_week_sin": 0.2, "day_of_week_cos": 0.98, "duration_min": 30, "geo_velocity_kmh": 0, "is_vpn": 0, "is_new_ip": 0, "mfa_status": 1, "error_rate": 0, "concurrent_sessions": 1, "risk_score_prev": 0.1, "tls_version_score": 1.0, "keystroke_pause_ms": 90}], "is_anomaly": False},
    {"events": [{"request_rate": 0.9, "page_diversity": 0.7, "action_frequency": 0.8, "hour_of_day_sin": 0.9, "hour_of_day_cos": 0.44, "day_of_week_sin": 0.3, "day_of_week_cos": 0.96, "duration_min": 60, "geo_velocity_kmh": 0, "is_vpn": 0, "is_new_ip": 0, "mfa_status": 1, "error_rate": 0, "concurrent_sessions": 2, "risk_score_prev": 0.2, "tls_version_score": 1.0, "keystroke_pause_ms": 110}], "is_anomaly": False},
    {"events": [{"request_rate": 10, "page_diversity": 0.9, "action_frequency": 0.9, "hour_of_day_sin": 0.5, "hour_of_day_cos": 0.87, "day_of_week_sin": 0.0, "day_of_week_cos": 1.0, "duration_min": 5, "geo_velocity_kmh": 850, "is_vpn": 1, "is_new_ip": 1, "mfa_status": 0, "error_rate": 0.3, "concurrent_sessions": 5, "risk_score_prev": 0.8, "tls_version_score": 0.5, "keystroke_pause_ms": 5}], "is_anomaly": True},
    {"events": [{"request_rate": 20, "page_diversity": 1.0, "action_frequency": 1.0, "hour_of_day_sin": 0.1, "hour_of_day_cos": 0.99, "day_of_week_sin": 0.9, "day_of_week_cos": 0.44, "duration_min": 2, "geo_velocity_kmh": 1200, "is_vpn": 1, "is_new_ip": 1, "mfa_status": 0, "error_rate": 0.5, "concurrent_sessions": 8, "risk_score_prev": 0.9, "tls_version_score": 0.3, "keystroke_pause_ms": 2}], "is_anomaly": True},
    {"events": [{"request_rate": 15, "page_diversity": 0.8, "action_frequency": 0.7, "hour_of_day_sin": 0.8, "hour_of_day_cos": 0.6, "day_of_week_sin": 0.5, "day_of_week_cos": 0.87, "duration_min": 1, "geo_velocity_kmh": 2000, "is_vpn": 1, "is_new_ip": 1, "mfa_status": 0, "error_rate": 0.4, "concurrent_sessions": 6, "risk_score_prev": 0.7, "tls_version_score": 0.4, "keystroke_pause_ms": 1}], "is_anomaly": True},
]


def initialize_detector() -> LSTMAnomalyDetector:
    runtime_detector = LSTMAnomalyDetector()
    if runtime_detector.load():
        return runtime_detector

    if allow_seed_bootstrap():
        print("No pre-trained LSTM anomaly model found. Training on seed data...")
        try:
            result = runtime_detector.train(SEED_SESSIONS)
        except ModelNotReadyError as err:
            runtime_detector.ready = False
            runtime_detector.ready_reason = f"seed bootstrap failed: {err}"
            return runtime_detector
        print(f"Seed training complete: {json.dumps(result, indent=2)}")
        return runtime_detector

    runtime_detector.ready = False
    runtime_detector.ready_reason = "model artifacts missing; seed bootstrap disabled"
    return runtime_detector


detector = initialize_detector()

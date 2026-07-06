"""
LSTM-based behavioral anomaly detection for user sessions.
Trains on session feature vectors and scores new sessions for anomaly probability.
"""

import json
import os
from typing import Any
import logging

MODEL_PATH = os.path.join(os.path.dirname(__file__), "lstm_model.keras")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "feature_scaler.json")
METRICS_PATH = os.path.join(os.path.dirname(__file__), "training_metrics.json")
logger = logging.getLogger(__name__)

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
            "trained_at": dt.datetime.now(dt.UTC).isoformat(),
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
    Build a temporal feature sequence for the LSTM.

    Instead of returning a single feature vector,
    generate one vector for each recent action so that the
    LSTM receives an actual behavioural sequence.
    """

    np = np_module()

    request_count = float(session_data.get("request_count", 0))
    duration_min = max(float(session_data.get("duration_min", 1)), 1.0)

    pages = session_data.get("pages_visited", []) or []
    actions = session_data.get("recent_actions", []) or []

    import datetime
    now = datetime.datetime.now()

    hour_sin = np.sin(2 * np.pi * now.hour / 24)
    hour_cos = np.cos(2 * np.pi * now.hour / 24)

    day_sin = np.sin(2 * np.pi * now.weekday() / 7)
    day_cos = np.cos(2 * np.pi * now.weekday() / 7)

    geo_velocity = float(session_data.get("geo_velocity_kmh", 0))
    is_vpn = 1.0 if session_data.get("is_vpn") else 0.0
    is_new_ip = 1.0 if session_data.get("is_new_ip") else 0.0
    mfa_status = 1.0 if session_data.get("mfa_verified") else 0.0
    concurrent_sessions = float(session_data.get("concurrent_sessions", 0))
    previous_risk = float(session_data.get("risk_score", 0))
    tls_score = float(session_data.get("tls_version_score", 1.0))

    if not actions:
        actions = [{}]

    sequence = []
    total_errors = 0

    for index, action in enumerate(actions, start=1):

        if action.get("eventType") == "api_error":
            total_errors += 1

        elapsed = max(duration_min * (index / len(actions)), 1.0)
        request_rate = request_count / elapsed
        action_frequency = index / elapsed
        page_diversity = min(len(set(pages)), index)
        error_rate = total_errors / index

        feature_vector = {
            "request_rate": request_rate,
            "page_diversity": page_diversity,
            "action_frequency": action_frequency,
            "hour_of_day_sin": hour_sin,
            "hour_of_day_cos": hour_cos,
            "day_of_week_sin": day_sin,
            "day_of_week_cos": day_cos,
            "duration_min": elapsed,
            "geo_velocity_kmh": geo_velocity,
            "is_vpn": is_vpn,
            "is_new_ip": is_new_ip,
            "mfa_status": mfa_status,
            "error_rate": error_rate,
            "concurrent_sessions": concurrent_sessions,
            "risk_score_prev": previous_risk,
            "tls_version_score": tls_score,
            "keystroke_pause_ms": float(
                action.get(
                    "keystroke_pause_ms",
                    session_data.get("keystroke_pause_ms", 0),
                )
            ),
        }
        sequence.append(feature_vector)
    return sequence

import random

def generate_session(
    *,
    anomaly: bool,
    base_request_rate: float,
    base_duration: float,
    geo_velocity: float,
    vpn: bool,
    new_ip: bool,
    mfa: bool,
    previous_risk: float,
):
    events = []

    total_errors = 0

    for i in range(12):

        request_rate = base_request_rate + random.uniform(-0.08, 0.08)
        page_diversity = min(1.0, 0.25 + i * 0.03 + random.uniform(-0.02, 0.02))
        action_frequency = min(1.0, 0.20 + i * 0.02 + random.uniform(-0.02, 0.02))

        if anomaly:
            if i >= 7:
                request_rate *= 2.5
                total_errors += 1

        error_rate = total_errors / (i + 1)

        events.append(
            {
                "request_rate": round(request_rate, 3),
                "page_diversity": round(page_diversity, 3),
                "action_frequency": round(action_frequency, 3),
                "hour_of_day_sin": 0.0,
                "hour_of_day_cos": 1.0,
                "day_of_week_sin": 0.0,
                "day_of_week_cos": 1.0,
                "duration_min": base_duration + i,
                "geo_velocity_kmh": geo_velocity,
                "is_vpn": int(vpn),
                "is_new_ip": int(new_ip),
                "mfa_status": int(mfa),
                "error_rate": round(error_rate, 3),
                "concurrent_sessions": 1 if not anomaly else random.randint(3, 8),
                "risk_score_prev": round(previous_risk + i * 0.01, 2),
                "tls_version_score": 1.0 if not anomaly else 0.4,
                "keystroke_pause_ms": (
                    random.randint(90, 130)
                    if not anomaly
                    else random.randint(2, 30)
                ),
            }
        )

    return {
        "events": events,
        "is_anomaly": anomaly,
    }


SEED_SESSIONS = [

    # -----------------------
    # NORMAL USERS (4)
    # -----------------------

    generate_session(
        anomaly=False,
        base_request_rate=0.50,
        base_duration=10,
        geo_velocity=0,
        vpn=False,
        new_ip=False,
        mfa=True,
        previous_risk=0.00,
    ),

    generate_session(
        anomaly=False,
        base_request_rate=0.70,
        base_duration=20,
        geo_velocity=12,
        vpn=False,
        new_ip=False,
        mfa=True,
        previous_risk=0.05,
    ),

    generate_session(
        anomaly=False,
        base_request_rate=0.90,
        base_duration=15,
        geo_velocity=35,
        vpn=False,
        new_ip=False,
        mfa=True,
        previous_risk=0.10,
    ),

    generate_session(
        anomaly=False,
        base_request_rate=1.20,
        base_duration=25,
        geo_velocity=18,
        vpn=False,
        new_ip=False,
        mfa=True,
        previous_risk=0.15,
    ),

    # -----------------------
    # ANOMALIES (3)
    # -----------------------

    generate_session(
        anomaly=True,
        base_request_rate=5,
        base_duration=5,
        geo_velocity=950,
        vpn=True,
        new_ip=True,
        mfa=False,
        previous_risk=0.70,
    ),

    generate_session(
        anomaly=True,
        base_request_rate=10,
        base_duration=3,
        geo_velocity=1500,
        vpn=True,
        new_ip=True,
        mfa=False,
        previous_risk=0.82,
    ),

    generate_session(
        anomaly=True,
        base_request_rate=18,
        base_duration=2,
        geo_velocity=2200,
        vpn=True,
        new_ip=True,
        mfa=False,
        previous_risk=0.90,
    ),
]


def initialize_detector() -> LSTMAnomalyDetector:
    runtime_detector = LSTMAnomalyDetector()
    if runtime_detector.load():
        return runtime_detector

    if allow_seed_bootstrap():
        logger.info("No pre-trained LSTM anomaly model found. Training on seed data")
        try:
            result = runtime_detector.train(SEED_SESSIONS)
        except ModelNotReadyError as err:
            runtime_detector.ready = False
            runtime_detector.ready_reason = f"seed bootstrap failed: {err}"
            return runtime_detector
        logger.info(
            "Seed training complete: %s",
            json.dumps(result, indent=2),
        )
        return runtime_detector

    runtime_detector.ready = False
    runtime_detector.ready_reason = "model artifacts missing; seed bootstrap disabled"
    return runtime_detector


detector = initialize_detector()

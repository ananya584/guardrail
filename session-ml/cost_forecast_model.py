import json
import os
from typing import Any

MODEL_PATH = os.path.join(os.path.dirname(__file__), "lstm_forecast_model.keras")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "forecast_scaler.json")

FEATURE_COLS = [
    "daily_token_count",
    "daily_cost",
    "model_count",
    "provider_diversity",
    "hour_of_day_sin",
    "hour_of_day_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "is_weekend",
    "budget_utilization_pct",
    "trend_velocity",
    "growth_rate",
    "avg_latency_ms",
    "error_rate",
    "alert_count",
]

SEQUENCE_LENGTH = 30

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


def skip_tensorflow_build() -> bool:
    return resolve_bool_env("SESSION_ML_SKIP_TF_BUILD", False)


class ModelNotReadyError(RuntimeError):
    pass


def np_module() -> Any:
    import numpy as np
    return np


class LSTMTimeSeriesForecaster:
    def __init__(self, *, build_model: bool = True) -> None:
        self.model: Any = None
        self.scaler: dict[str, Any] = {}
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
            keras.layers.Dense(1, activation="linear"),
        ])
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="mse",
            metrics=["mae"],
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
        forecast = float(self.model.predict(X, verbose=0)[0][0])
        return round(forecast, 4)

    def train(self, data: list[dict[str, Any]]) -> dict[str, float]:
        import tensorflow as tf
        np = np_module()

        if self.model is None:
            if skip_tensorflow_build():
                raise ModelNotReadyError("tensorflow build skipped; cannot train model")
            self._build_model()

        sequences = []
        targets = []
        for series in data:
            events = series.get("events", [])
            if len(events) < SEQUENCE_LENGTH:
                continue
            for i in range(len(events) - SEQUENCE_LENGTH):
                seq = events[i:i + SEQUENCE_LENGTH]
                target = events[i + SEQUENCE_LENGTH]
                vectors = [[e.get(c, 0.0) for c in FEATURE_COLS] for e in seq]
                sequences.append(vectors)
                targets.append(target.get("daily_cost", 0.0))

        if not sequences:
            return {"trained": False, "samples": 0}

        X = np.array(sequences, dtype=np.float32)
        y = np.array(targets, dtype=np.float32)

        mean = X.mean(axis=(0, 1)).tolist()
        std = X.std(axis=(0, 1)).tolist()
        self.scaler = {"mean": mean, "std": std}
        with open(SCALER_PATH, "w") as f:
            json.dump(self.scaler, f)

        X_norm = (X - np.array(mean)) / (np.array(std) + 1e-8)

        history = self.model.fit(
            X_norm, y,
            epochs=30,
            batch_size=32,
            validation_split=0.2,
            verbose=0,
        )

        self.model.save(MODEL_PATH)
        val_loss = float(history.history["val_loss"][-1]) if history.history.get("val_loss") else 0
        val_mae = float(history.history.get("val_mae", [0])[-1]) if history.history.get("val_mae") else 0
        return {
            "trained": True,
            "samples": len(sequences),
            "epochs": 30,
            "val_loss": round(val_loss, 4),
            "val_mae": round(val_mae, 4),
        }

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
            self.ready = True
            self.ready_reason = "loaded model artifacts"
            return True
        self.ready = False
        self.ready_reason = "model artifacts not found"
        return False

    def get_boot_status(self) -> dict[str, Any]:
        return {
            "ready": self.ready and self.model is not None,
            "reason": self.ready_reason,
            "runtime_env": session_ml_runtime_env(),
            "seed_bootstrap_allowed": allow_seed_bootstrap(),
            "artifacts_present": os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH),
        }


def compute_forecast_features(usage_data: dict) -> list[dict[str, float]]:
    np = np_module()
    daily_records = usage_data.get("daily_records", []) or []
    if not daily_records:
        return [{}]

    result = []
    for idx, record in enumerate(daily_records):
        total_tokens = record.get("total_tokens", 0)
        cost = record.get("cost", 0)
        model_count = record.get("model_count", 1)
        provider_diversity = record.get("provider_diversity", 1)

        import datetime
        ts_str = record.get("timestamp", "")
        if ts_str:
            try:
                ts = datetime.datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                ts = datetime.datetime.now() - datetime.timedelta(days=len(daily_records) - 1 - idx)
        else:
            ts = datetime.datetime.now() - datetime.timedelta(days=len(daily_records) - 1 - idx)
        features = {
            "daily_token_count": float(total_tokens),
            "daily_cost": float(cost),
            "model_count": float(model_count),
            "provider_diversity": float(provider_diversity),
            "hour_of_day_sin": float(np.sin(2 * np.pi * ts.hour / 24)),
            "hour_of_day_cos": float(np.cos(2 * np.pi * ts.hour / 24)),
            "day_of_week_sin": float(np.sin(2 * np.pi * ts.weekday() / 7)),
            "day_of_week_cos": float(np.cos(2 * np.pi * ts.weekday() / 7)),
            "is_weekend": 1.0 if ts.weekday() >= 5 else 0.0,
            "budget_utilization_pct": float(record.get("budget_utilization_pct", 0)),
            "trend_velocity": float(record.get("trend_velocity", 0)),
            "growth_rate": float(record.get("growth_rate", 0)),
            "avg_latency_ms": float(record.get("avg_latency_ms", 0)),
            "error_rate": float(record.get("error_rate", 0)),
            "alert_count": float(record.get("alert_count", 0)),
        }
        result.append(features)
    return result


SEED_SERIES = [
    {"daily_records": [{"daily_token_count": 1000, "daily_cost": 0.05, "model_count": 2, "provider_diversity": 1, "hour_of_day_sin": 0.0, "hour_of_day_cos": 1.0, "day_of_week_sin": 0.0, "day_of_week_cos": 1.0, "is_weekend": 0, "budget_utilization_pct": 10, "trend_velocity": 0, "growth_rate": 0.01, "avg_latency_ms": 500, "error_rate": 0, "alert_count": 0} for _ in range(40)], "cost": [0.05] * 40},
    {"daily_records": [{"daily_token_count": 5000, "daily_cost": 0.25, "model_count": 3, "provider_diversity": 2, "hour_of_day_sin": 0.0, "hour_of_day_cos": 1.0, "day_of_week_sin": 0.0, "day_of_week_cos": 1.0, "is_weekend": 0, "budget_utilization_pct": 30, "trend_velocity": 0.5, "growth_rate": 0.02, "avg_latency_ms": 600, "error_rate": 0.01, "alert_count": 1} for _ in range(40)], "cost": [0.25] * 40},
    {"daily_records": [{"daily_token_count": 10000, "daily_cost": 0.50, "model_count": 4, "provider_diversity": 3, "hour_of_day_sin": 0.0, "hour_of_day_cos": 1.0, "day_of_week_sin": 0.0, "day_of_week_cos": 1.0, "is_weekend": 0, "budget_utilization_pct": 50, "trend_velocity": 1.0, "growth_rate": 0.05, "avg_latency_ms": 700, "error_rate": 0.02, "alert_count": 2} for _ in range(40)], "cost": [0.50] * 40},
]


def initialize_forecaster() -> LSTMTimeSeriesForecaster:
    runtime_forecaster = LSTMTimeSeriesForecaster()
    if runtime_forecaster.load():
        return runtime_forecaster

    if allow_seed_bootstrap():
        print("No pre-trained LSTM forecast model found. Training on seed data...")
        try:
            result = runtime_forecaster.train(SEED_SERIES)
        except ModelNotReadyError as err:
            runtime_forecaster.ready = False
            runtime_forecaster.ready_reason = f"seed bootstrap failed: {err}"
            return runtime_forecaster
        print(f"Seed training complete: {json.dumps(result, indent=2)}")
        return runtime_forecaster

    runtime_forecaster.ready = False
    runtime_forecaster.ready_reason = "model artifacts missing; seed bootstrap disabled"
    return runtime_forecaster


forecaster = initialize_forecaster()

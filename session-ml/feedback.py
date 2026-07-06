"""
Feedback loop for continuous learning.
Ingests FP/FN corrections from scanners and users, stores them in
a persistent JSONL log, and surfaces them for retraining pipelines.
"""

import json
import os
import datetime
from typing import Any
import logging
from logging.handlers import RotatingFileHandler

FEEDBACK_LOG_DIR = os.path.join(os.path.dirname(__file__), "feedback")
FEEDBACK_LOG_PATH = os.path.join(FEEDBACK_LOG_DIR, "feedback_log.jsonl")
FEEDBACK_METRICS_PATH = os.path.join(FEEDBACK_LOG_DIR, "feedback_metrics.json")

logger = logging.getLogger("feedback")
_feedback_handler: RotatingFileHandler | None = None

def _ensure_dir() -> None:
    os.makedirs(FEEDBACK_LOG_DIR, exist_ok=True)

def _configure_logger() -> None:
    global _feedback_handler

    if _feedback_handler is not None:
        return

    _ensure_dir()

    _feedback_handler = RotatingFileHandler(
        FEEDBACK_LOG_PATH,
        maxBytes=5 * 1024 * 1024,   # 5 MB
        backupCount=5,
        encoding="utf-8",
    )

    _feedback_handler.setFormatter(logging.Formatter("%(message)s"))

    logger.setLevel(logging.INFO)
    if _feedback_handler not in logger.handlers:
        logger.addHandler(_feedback_handler)
    logger.propagate = False

def log_feedback(entry: dict[str, Any]) -> dict[str, Any]:
    _configure_logger()

    now = datetime.datetime.now(datetime.timezone.utc)

    record = {
        "id": f"fb_{now.strftime('%Y%m%d%H%M%S%f')}",
        "timestamp": now.isoformat(),
        "activity_id": entry.get("activity_id", ""),
        "device_pubkey": entry.get("device_pubkey", ""),
        "domain": entry.get("domain", ""),
        "predicted_threat": bool(entry.get("predicted_threat", False)),
        "user_correction": bool(entry.get("user_correction", False)),
        "label": entry.get("label", ""),
        "source": entry.get("source", "manual"),
        "notes": entry.get("notes", ""),
        "original_score": float(entry.get("original_score", 0.0)),
        "ensemble_score": float(entry.get("ensemble_score", 0.0)),
        "corrected_score": float(entry.get("corrected_score", 0.0)),
        "model_version_xgb": entry.get("model_version_xgb", ""),
        "model_version_lstm": entry.get("model_version_lstm", ""),
    }

    logger.info(json.dumps(record, ensure_ascii=False))

    _update_metrics()
    return record

def _update_metrics() -> None:
    records = load_feedback()
    total = len(records)
    fp_count = sum(1 for r in records if r.get("label") == "FP")
    fn_count = sum(1 for r in records if r.get("label") == "FN")
    tp_count = sum(1 for r in records if r.get("label") == "TP")
    tn_count = sum(1 for r in records if r.get("label") == "TN")
    total_corrected = fp_count + fn_count + tp_count + tn_count

    metrics = {
        "total_feedback": total,
        "false_positives": fp_count,
        "false_negatives": fn_count,
        "true_positives": tp_count,
        "true_negatives": tn_count,
        "total_corrected": total_corrected,
        "fp_rate": round(fp_count / total, 4) if total > 0 else 0.0,
        "fn_rate": round(fn_count / total, 4) if total > 0 else 0.0,
        "by_source": {},
        "last_24h": 0,
    }

    now = datetime.datetime.now(datetime.timezone.utc)
    for r in records:
        src = r.get("source", "unknown")
        metrics["by_source"].setdefault(src, 0)
        metrics["by_source"][src] += 1
        ts_str = r.get("timestamp", "")
        try:
            ts = datetime.datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            if (now - ts).total_seconds() < 86400:
                metrics["last_24h"] += 1
        except (ValueError, AttributeError):
            pass

    with open(FEEDBACK_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def load_feedback(limit: int = 0) -> list[dict[str, Any]]:
    _ensure_dir()
    if not os.path.exists(FEEDBACK_LOG_PATH):
        return []
    records: list[dict[str, Any]] = []
    with open(FEEDBACK_LOG_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    if limit > 0:
        records = records[-limit:]
    return records

def get_feedback_metrics() -> dict[str, Any]:
    if os.path.exists(FEEDBACK_METRICS_PATH):
        try:
            with open(FEEDBACK_METRICS_PATH, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            pass
    return {
        "total_feedback": 0,
        "false_positives": 0,
        "false_negatives": 0,
        "true_positives": 0,
        "true_negatives": 0,
        "total_corrected": 0,
        "fp_rate": 0.0,
        "fn_rate": 0.0,
        "by_source": {},
        "last_24h": 0,
    }
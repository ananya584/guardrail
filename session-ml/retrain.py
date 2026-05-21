"""
Model versioning, A/B evaluation, and rollback for the retraining pipeline.
Maintains last 3 model versions per model type (XGBoost, LSTM).
Automatically reverts if AUC regresses more than 2% on holdout set.
"""

import datetime
import json
import os
import shutil
from typing import Any

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
AUC_REGRESSION_THRESHOLD = 0.02  # 2% max AUC regression
MAX_VERSIONS = 3


def _models_dir_for(model_type: str) -> str:
    path = os.path.join(MODELS_DIR, model_type)
    os.makedirs(path, exist_ok=True)
    return path


def _version_tag() -> str:
    return datetime.datetime.utcnow().strftime("v%Y%m%d_%H%M%S")


def _git_sha() -> str:
    try:
        import subprocess
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return result.stdout.strip()[:8] if result.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def save_version(
    model_type: str,
    artifact_paths: dict[str, str],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Archive current model artifacts as a new version, evicting oldest if > MAX_VERSIONS."""
    tag = _version_tag()
    sha = _git_sha()
    version_dir = os.path.join(_models_dir_for(model_type), tag)
    os.makedirs(version_dir, exist_ok=True)

    manifest: dict[str, Any] = {
        "version": tag,
        "git_sha": sha,
        "created_at": datetime.datetime.utcnow().isoformat() + "Z",
        "model_type": model_type,
        "metrics": metrics,
        "files": {},
    }

    for name, src_path in artifact_paths.items():
        if os.path.exists(src_path):
            dst = os.path.join(version_dir, os.path.basename(src_path))
            shutil.copy2(src_path, dst)
            manifest["files"][name] = os.path.basename(src_path)

    manifest_path = os.path.join(version_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # Evict oldest if over limit
    versions = sorted(get_versions(model_type))
    while len(versions) > MAX_VERSIONS:
        oldest = versions[0]
        shutil.rmtree(os.path.join(_models_dir_for(model_type), oldest))
        versions = sorted(get_versions(model_type))

    return manifest


def get_versions(model_type: str) -> list[str]:
    base = _models_dir_for(model_type)
    if not os.path.isdir(base):
        return []
    return sorted(
        d for d in os.listdir(base)
        if os.path.isdir(os.path.join(base, d)) and d.startswith("v")
    )


def get_version_manifest(model_type: str, version: str) -> dict[str, Any] | None:
    path = os.path.join(_models_dir_for(model_type), version, "manifest.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def latest_version(model_type: str) -> str | None:
    versions = get_versions(model_type)
    return versions[-1] if versions else None


def evaluate_regression(
    model_type: str,
    current_auc: float,
    holdout_auc: float,
) -> dict[str, Any]:
    """
    A/B evaluation gate. Returns rollback recommendation if AUC regresses
    more than 2% on the holdout set.
    """
    regression = current_auc - holdout_auc
    relative_regression = regression / current_auc if current_auc > 0 else 0.0
    should_rollback = relative_regression > AUC_REGRESSION_THRESHOLD

    result = {
        "model_type": model_type,
        "current_auc": round(current_auc, 4),
        "holdout_auc": round(holdout_auc, 4),
        "absolute_regression": round(regression, 4),
        "relative_regression": round(relative_regression, 4),
        "regression_threshold": AUC_REGRESSION_THRESHOLD,
        "should_rollback": should_rollback,
    }

    if should_rollback:
        prev = get_previous_version(model_type)
        result["rollback_to"] = prev

    return result


def get_previous_version(model_type: str) -> str | None:
    versions = get_versions(model_type)
    if len(versions) >= 2:
        return versions[-2]
    return None


def rollback(model_type: str) -> dict[str, Any]:
    """Restore the previous model version's artifacts to the live paths."""
    prev = get_previous_version(model_type)
    if not prev:
        return {"rolled_back": False, "error": "no previous version available"}

    prev_dir = os.path.join(_models_dir_for(model_type), prev)
    manifest = get_version_manifest(model_type, prev)
    if not manifest:
        return {"rolled_back": False, "error": "previous version manifest not found"}

    live_dir = os.path.dirname(os.path.dirname(__file__))
    restored: list[str] = []

    for name, filename in manifest.get("files", {}).items():
        src = os.path.join(prev_dir, filename)
        dst = os.path.join(live_dir, filename)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            restored.append(filename)

    return {
        "rolled_back": True,
        "model_type": model_type,
        "version": prev,
        "restored_files": restored,
    }


def list_model_history() -> list[dict[str, Any]]:
    """Return summary of all model versions across all types."""
    history: list[dict[str, Any]] = []
    for model_type in ("xgb", "lstm"):
        for ver in reversed(get_versions(model_type)):
            manifest = get_version_manifest(model_type, ver)
            if manifest:
                history.append({
                    "version": ver,
                    "model_type": model_type,
                    "created_at": manifest.get("created_at", ""),
                    "git_sha": manifest.get("git_sha", ""),
                    "accuracy": manifest.get("metrics", {}).get("accuracy"),
                    "auc": manifest.get("metrics", {}).get("auc"),
                })
    return history

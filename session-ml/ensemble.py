"""
Ensemble risk engine — fuses rule-based, XGBoost, and LSTM scores into
a single decision with explainability.

Architecture per Section 19.2:
  Layer 1: Rules (fast path) — 125+ known-safe/block patterns
  Layer 2: XGBoost — static/structural features
  Layer 3: LSTM — temporal sequence anomaly
  Meta-Fusion: weighted average W1*R + W2*XGB + W3*LSTM
  Action Decider: score thresholds for allow/monitor/warn/block
"""

import json
import math
import os
from typing import Any

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "ensemble_weights.json")

# Default fusion weights (LSTM gets highest weight due to sequence context)
DEFAULT_WEIGHTS = {
    "rule": 0.20,
    "xgb": 0.35,
    "lstm": 0.45,
}

ACTION_THRESHOLDS = {
    "block": 0.80,
    "warn": 0.50,
    "monitor": 0.30,
    "allow": 0.0,
}

KNOWN_SAFE_DOMAINS: set[str] = {
    "api.openai.com", "api.anthropic.com", "api.mistral.ai",
    "api.perplexity.ai", "oauth2.googleapis.com", "firestore.googleapis.com",
    "identitytoolkit.googleapis.com", "securetoken.googleapis.com",
    "api.amplitude.com", "api.mixpanel.com", "app.posthog.com",
    "logs.browser-intake-datadoghq.com", "mobile.events.datadoghq.com",
    "api.segment.io", "cdn.segment.com", "js.stripe.com", "api.stripe.com",
    "apps.apple.com", "itunes.apple.com", "play.googleapis.com",
    "api.github.com", "github.com", "objects.githubusercontent.com",
}

KNOWN_BLOCK_DOMAINS: set[str] = {
    "malware.testing.google.test",
    "phishing.tesla.com",
    "evil.com",
}

KNOWN_SAFE_APPS: set[str] = {
    "ChatGPT", "Claude", "Perplexity", "Mistral AI",
    "YouTube", "Google Maps", "Gmail", "Google Drive",
    "WhatsApp", "Signal", "Telegram", "Slack",
    "GitHub", "Outlook", "Microsoft Teams",
}

HIGH_BLOCK_PORTS: set[int] = {22, 23, 3389, 5900, 6379, 27017, 5432}


def _action_for_score(score: float) -> str:
    if score >= ACTION_THRESHOLDS["block"]:
        return "block"
    if score >= ACTION_THRESHOLDS["warn"]:
        return "warn"
    if score >= ACTION_THRESHOLDS["monitor"]:
        return "monitor"
    return "allow"


class EnsembleFusion:
    def __init__(self) -> None:
        self.weights: dict[str, float] = dict(DEFAULT_WEIGHTS)
        self.load_weights()

    def load_weights(self) -> None:
        if os.path.exists(WEIGHTS_PATH):
            try:
                with open(WEIGHTS_PATH) as f:
                    loaded = json.load(f)
                for k in ("rule", "xgb", "lstm"):
                    if k in loaded:
                        self.weights[k] = float(loaded[k])
            except (json.JSONDecodeError, ValueError):
                pass

    def save_weights(self) -> None:
        with open(WEIGHTS_PATH, "w") as f:
            json.dump(self.weights, f, indent=2)

    def set_weights(self, rule: float | None = None, xgb: float | None = None, lstm: float | None = None) -> dict[str, float]:
        if rule is not None:
            self.weights["rule"] = rule
        if xgb is not None:
            self.weights["xgb"] = xgb
        if lstm is not None:
            self.weights["lstm"] = lstm
        total = sum(self.weights.values())
        if total > 0:
            for k in self.weights:
                self.weights[k] /= total
        self.save_weights()
        return dict(self.weights)

    def rule_score(self, features: dict[str, Any]) -> float:
        """Fast-path rule-based scoring: known domains, ports, app names, DNS entropy."""
        score = 0.0
        reasons: list[str] = []

        domain = str(features.get("domain", "")).lower()
        app_name = str(features.get("appName", "") or features.get("app_name", ""))
        port = int(features.get("port", 443))
        method = str(features.get("method", ""))

        # Known-safe domains → score floor
        if domain in KNOWN_SAFE_DOMAINS:
            score = 0.0
            reasons.append("known-safe domain")
            return score, reasons

        # Known-block domains
        if domain in KNOWN_BLOCK_DOMAINS:
            score = 1.0
            reasons.append("known-block domain")
            return score, reasons

        # HTTPS always safer than plain HTTP for AI traffic
        if port == 80 and method != "CONNECT":
            score += 0.15
            reasons.append("plain HTTP (no TLS)")

        # High-risk ports
        if port in HIGH_BLOCK_PORTS:
            score += 0.6
            reasons.append(f"high-risk port {port}")

        # Known-safe apps reduce score
        if app_name in KNOWN_SAFE_APPS:
            score = max(0, score - 0.3)
            reasons.append("known-safe app")

        # High DNS entropy suggests DGA domain
        domain_entropy = features.get("domain_entropy", 0)
        if isinstance(domain_entropy, (int, float)) and domain_entropy > 3.5:
            score += 0.3
            reasons.append("high domain entropy (DGA?)")

        # SSH-like or non-standard methods
        if method in ("SSH", "TELNET", "RDP"):
            score += 0.5
            reasons.append(f"suspicious protocol: {method}")

        # Unknown app on non-standard port
        if not app_name and port not in (80, 443):
            score += 0.2
            reasons.append("unknown app on non-standard port")

        score = max(0.0, min(1.0, score))
        return score, reasons

    def fuse(self, rule_score: float, xgb_score: float, lstm_score: float) -> dict[str, Any]:
        total = self.weights["rule"] + self.weights["xgb"] + self.weights["lstm"]
        if total == 0:
            combined = 0.0
        else:
            combined = (
                self.weights["rule"] * rule_score
                + self.weights["xgb"] * xgb_score
                + self.weights["lstm"] * lstm_score
            ) / total

        contributions = {
            "rule": round(self.weights["rule"] * rule_score / total, 4),
            "xgb": round(self.weights["xgb"] * xgb_score / total, 4),
            "lstm": round(self.weights["lstm"] * lstm_score / total, 4),
        }

        top_contributors = sorted(
            contributions.items(),
            key=lambda x: x[1],
            reverse=True,
        )

        action = _action_for_score(combined)

        return {
            "score": round(combined, 4),
            "action": action,
            "contributions": contributions,
            "weights": dict(self.weights),
            "top_3_contributors": top_contributors[:3],
        }

    def analyze(self, activity: dict[str, Any], xgb_score: float, lstm_score: float) -> dict[str, Any]:
        r_score, r_reasons = self.rule_score(activity)
        result = self.fuse(
            rule_score=r_score,
            xgb_score=xgb_score,
            lstm_score=lstm_score,
        )
        result["rule_score"] = round(r_score, 4)
        result["xgb_score"] = round(xgb_score, 4)
        result["lstm_score"] = round(lstm_score, 4)
        result["rule_reasons"] = r_reasons
        return result

    def calibrate(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        """Grid search over weight combinations to maximize AUC on labelled samples."""
        import numpy as np
        from sklearn.metrics import roc_auc_score

        if not samples:
            return {"calibrated": False, "error": "no samples"}

        labels = np.array([s.get("is_threat", False) for s in samples], dtype=np.int32)
        rule_scores = np.array([s.get("rule_score", 0) for s in samples], dtype=np.float64)
        xgb_scores = np.array([s.get("xgb_score", 0) for s in samples], dtype=np.float64)
        lstm_scores = np.array([s.get("lstm_score", 0) for s in samples], dtype=np.float64)

        best_auc = 0.0
        best_weights = dict(self.weights)

        for wr in range(0, 11):
            for wx in range(0, 11 - wr):
                wl = 10 - wr - wx
                wr_f, wx_f, wl_f = wr / 10, wx / 10, wl / 10
                if wl_f == 0:
                    continue
                total = wr_f + wx_f + wl_f
                fused = (wr_f * rule_scores + wx_f * xgb_scores + wl_f * lstm_scores) / total
                try:
                    auc = roc_auc_score(labels, fused)
                except ValueError:
                    continue
                if auc > best_auc:
                    best_auc = auc
                    best_weights = {"rule": wr_f, "xgb": wx_f, "lstm": wl_f}

        self.weights = best_weights
        self.save_weights()

        return {
            "calibrated": True,
            "weights": best_weights,
            "auc": round(float(best_auc), 4),
            "grid_steps": 66,
        }

    def status(self) -> dict[str, Any]:
        return {
            "weights": dict(self.weights),
            "thresholds": ACTION_THRESHOLDS,
            "calibrated": os.path.exists(WEIGHTS_PATH),
        }


ensemble = EnsembleFusion()

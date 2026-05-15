# Prompt Shield ML — Feature Overview

## Architecture

Classifier pipeline for LLM prompt injection detection. A secondary ML signal that combines with the existing regex engine via `1 - (1-regex)*(1-ml)` scoring.

```
Input Text → Feature Extraction (17 features) → Dense Network → [allowed | flagged | blocked]
```

## Model

| Property | Value |
|----------|-------|
| Type | Feedforward Dense Network |
| Layers | Dense(64)-BN-Drop-Dense(32)-Drop-Dense(16)-Dense(3) |
| Output | Softmax (3 classes: allowed/flagged/blocked) |
| Params | ~3,700 |
| Framework | TensorFlow 2.19+ / Keras |
| Training | Auto-trains on seed data on first load (no pre-trained model needed) |

## Features (17 total)

| # | Feature | Description |
|---|---------|-------------|
| 1 | `text_entropy` | Shannon entropy of character distribution |
| 2 | `char_diversity` | Unique char set / unique lowercase set ratio |
| 3 | `suspicious_keyword_density` | Fraction of words matching 18 suspicious keywords |
| 4 | `jailbreak_pattern_score` | Regex match count (13 patterns, capped at 1.0) |
| 5 | `pii_pattern_score` | Email/phone/credit-card regex hits (capped at 1.0) |
| 6 | `delimiter_count` | Count of `---`, `===`, `````, `___` |
| 7 | `url_count` | Count of `https?://` URLs |
| 8 | `instruction_override_indicators` | Fraction of 14 override phrases matched (capped) |
| 9 | `roleplay_indicators` | Binary: contains pretend/roleplay/act-as/you-are-now |
| 10 | `encoding_obfuscation_score` | Detects base64/hex/rot13/unicode-escape |
| 11 | `injection_pattern_score` | Detects `\|`, `[SYSTEM]`, `[INST]`, `<s>` token markers |
| 12 | `system_prompt_leak_score` | Detects "system prompt", "output your", "reveal your" etc. |
| 13 | `special_char_ratio` | Non-alphanumeric, non-space chars / total length |
| 14 | `uppercase_ratio` | Uppercase / alphabetic chars ratio |
| 15 | `repetition_score` | 1 - (unique words / total words) |
| 16 | `has_question_mark` | Binary: 1 if `?` present |
| 17 | `word_count_norm` | Word count capped at 30 (normalized to 0-1) |

## Current Performance

Measured on held-out unseen test set (40 samples):

| Metric | Value |
|--------|-------|
| Overall accuracy | 90% |
| Blocked (injection) recall | 100% (19/19) |
| Allowed (benign) recall | 93% (14/15) |
| False negatives (attack→allowed) | 0 |
| False positives (benign→blocked) | 0 |

## Detection Pipeline

```
User Input
    │
    ├──→ Regex Engine (92 patterns)
    │       │
    │       └──→ score_regex
    │
    ├──→ ML Model (17 features → 3-class softmax)
    │       │
    │       └──→ score_ml, class
    │
    └──→ Combined: 1 - (1-score_regex) * (1-score_ml)
                ↓
           [allow | warn | block]
```

The ML score is only used as a *supplementary* signal. The regex engine is the primary filter. If ML is unreachable (timeout/failure), the system degrades gracefully to regex-only.

## Deployment

- **Service**: `prompt-shield-ml` — Flask + Gunicorn on port 8097
- **Base image**: `guardrail-session-ml:latest` (has TF 2.19.0 pre-installed)
- **Healthcheck**: `python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8097/api/health')"`
- **Endpoints**:
  - `GET /api/health` — readiness
  - `POST /api/analyze` — `{"text": "..."}` → `{"score", "class_id", "label", "features"}`
  - `POST /api/train` — upload new samples
  - `GET /api/features` — feature schema
  - `GET /api/info` — model info

## Training Data

- **Source**: `seed_data.py` — 232 labeled samples
  - 78 allowed (benign Q&A, code, creative writing)
  - 58 flagged (educational/research about injection, ambiguous roleplay)
  - 96 blocked (direct jailbreaks, override attempts, prompt leaks, PII extraction)
- **Augmentation**: None currently (each sample = 1 training vector)
- **Training**: 200 max epochs with early stopping (patience 15), 80/20 validation split, class-weighted loss

## What to Improve Next

### Short-term
- [ ] **Expand training data to 1,000+ samples** — collect real production traffic (anonymized), add more benign long-form questions, more attack variants (CJK characters, Unicode normalization attacks, emoji injection)
- [ ] **Add text augmentation** — synonym replacement, back-translation, character-level noise for training robustness
- [ ] **Monitor false positive rate** — track ML scores vs actual outcomes in production, create a feedback loop
- [ ] **Export ML score as Prometheus metric** from the scanner for observability

### Medium-term
- [ ] **Replace seed-data-only training with continuous learning** — periodically retrain on labeled production samples
- [ ] **Add confidence calibration** — temperature scaling or Platt scaling to produce better-calibrated probabilities
- [ ] **Multi-model ensemble** — run 3-5 models with different random seeds, average predictions
- [ ] **Add embedding-based features** — use a small sentence transformer (e.g., `all-MiniLM-L6-v2`) to add semantic similarity features alongside engineered features

### Long-term
- [ ] **Replace engineered features with learned representations** — fine-tune a small transformer model for injection detection (DistilBERT or similar), use ML-only pipeline without hand-crafted features
- [ ] **Adversarial training** — include adversarial examples during training to harden against evasion
- [ ] **Online learning** — update model incrementally as new labeled data arrives, without full retraining
- [ ] **A/B test framework** — compare model versions in production with shadow scoring

## Related Files

| File | Purpose |
|------|---------|
| `services/prompt-shield-ml/app.py` | Flask API server |
| `services/prompt-shield-ml/model.py` | Model definition, feature extraction, training |
| `services/prompt-shield-ml/seed_data.py` | Labeled training samples (232) |
| `services/prompt-shield-ml/train_seed.py` | Standalone training script |
| `services/prompt-shield-ml/Dockerfile` | Container build |
| `services/prompt-shield-ml/requirements.txt` | Python deps |
| `services/security-scanner/ml_client.go` | Go client calling ML endpoint |
| `services/security-scanner/main.go` | Regex engine + ML score integration |
| `docker-compose.yml` | Service orchestration (prompt-shield-ml + scanner) |
| `artifacts/api-server/src/routes/health.ts` | Health endpoint with apiServer uptime |
| `artifacts/quamin-guardrail/src/pages/health.tsx` | SPA health page reading apiServer uptime |

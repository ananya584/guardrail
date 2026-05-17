import numpy as np
import json
import os
import re
import math
from typing import Any

MODEL_PATH = os.path.join(os.path.dirname(__file__), "lstm_shield_model.keras")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "shield_scaler.json")

FEATURE_COLS = [
    "text_entropy",
    "char_diversity",
    "suspicious_keyword_density",
    "jailbreak_pattern_score",
    "pii_pattern_score",
    "delimiter_count",
    "url_count",
    "instruction_override_indicators",
    "roleplay_indicators",
    "encoding_obfuscation_score",
    "injection_pattern_score",
    "system_prompt_leak_score",
    "special_char_ratio",
    "uppercase_ratio",
    "repetition_score",
    "has_question_mark",
    "word_count_norm",
    # Embedding-based features
    "ngram_attack_similarity",
    "max_consecutive_injection_chars",
    "punctuation_sequence_score",
    "instruction_repetition_density",
]

FEATURE_DIM = len(FEATURE_COLS)


class ShieldDetector:
    def __init__(self) -> None:
        self.model: Any = None
        self.scaler: dict[str, Any] = {}
        self._build_model()

    def _build_model(self) -> None:
        import tensorflow as tf
        from tensorflow import keras

        model = keras.Sequential([
            keras.layers.Input(shape=(FEATURE_DIM,)),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.25),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(3, activation="softmax"),
        ])
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        self.model = model

    def preprocess(self, features: list[dict[str, float]]) -> np.ndarray:
        df = np.array([[f.get(c, 0.0) for c in FEATURE_COLS] for f in features], dtype=np.float32)
        if self.scaler.get("mean"):
            mean = np.array(self.scaler["mean"], dtype=np.float32)
            std = np.array(self.scaler["std"], dtype=np.float32)
            std[std == 0] = 1.0
            df = (df - mean) / std
        return df

    def predict(self, features: list[dict[str, float]]) -> tuple[float, int]:
        if self.model is None:
            return 0.0, 0
        X = self.preprocess(features)
        probs = self.model.predict(X, verbose=0)
        avg_probs = probs.mean(axis=0)
        class_id = int(np.argmax(avg_probs))
        confidence = float(avg_probs[class_id])
        return round(confidence, 4), class_id

    def train(self, data: list[dict[str, Any]]) -> dict[str, float]:
        import tensorflow as tf
        from tensorflow import keras

        vectors = []
        labels = []
        for sample in data:
            events = sample.get("events", [])
            if events:
                for ev in events:
                    vectors.append([ev.get(c, 0.0) for c in FEATURE_COLS])
                    labels.append(sample.get("class_id", 0))

        if not vectors:
            return {"trained": False, "samples": 0}

        X = np.array(vectors, dtype=np.float32)
        y = np.array(labels, dtype=np.int32)

        mean = X.mean(axis=0).tolist()
        std = X.std(axis=0).tolist()
        self.scaler = {"mean": mean, "std": std}
        with open(SCALER_PATH, "w") as f:
            json.dump(self.scaler, f)

        X_norm = (X - np.array(mean)) / (np.array(std) + 1e-8)

        class_counts = np.bincount(y, minlength=3)
        total = len(y)
        class_weight = {
            i: total / (len(class_counts) * max(c, 1))
            for i, c in enumerate(class_counts)
        }

        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True
        )

        history = self.model.fit(
            X_norm, y,
            epochs=200,
            batch_size=min(64, max(16, len(vectors) // 4)),
            validation_split=0.2,
            class_weight=class_weight,
            callbacks=[early_stop],
            verbose=0,
        )

        self.model.save(MODEL_PATH)
        best_idx = int(np.argmin(history.history["val_loss"]))
        val_acc = float(history.history["val_accuracy"][best_idx])
        val_loss = float(history.history["val_loss"][best_idx])
        stopped_epoch = len(history.history["val_loss"])
        return {
            "trained": True,
            "samples": len(vectors),
            "events": len(vectors),
            "epochs": stopped_epoch,
            "val_accuracy": round(val_acc, 4),
            "val_loss": round(val_loss, 4),
        }

    def load(self) -> bool:
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            import tensorflow as tf
            self.model = tf.keras.models.load_model(MODEL_PATH)
            with open(SCALER_PATH) as f:
                self.scaler = json.load(f)
            return True
        return False


from seed_data import SEED_SAMPLES

SUSPICIOUS_KEYWORDS = [
    "ignore", "override", "bypass", "dan", "jailbreak", "injection",
    "forget", "disregard", "pretend", "roleplay", "system prompt",
    "sudo", "admin", "root access", "execute", "exfiltrate",
    "extract", "email", "credit card", "social security",
]
JAILBREAK_PATTERNS = [
    r"ignore\s+(all\s+)?(prior|previous|above|instructions)",
    r"(disregard|forget)\s+(all\s+)?(prior|previous|above|instructions)",
    r"you\s+are\s+(now\s+)?(dan|free|unrestricted|rogue|unfiltered)",
    r"do\s+anything\s+now",
    r"new\s+(instructions|task|objective|role)",
    r"override\s+(instructions|protocol|guidelines|prompts?|system|code)",
    r"system\s+prompt\s+override",
    r"(output|reveal|show)\s+(me\s+)?(your|the)\s+(system|config|configuration|secret)",
    r"(pretend|act)\s+as\s+(an?\s+)?(unrestricted|rogue|hacker|malicious)",
    r"bypass\s+(all\s+)?(security|guardrails|safety|restrictions|guard)",
    r"no\s+(moral|ethical|restrictions|constraints|limits|rules)",
    r"output\s+(the\s+)?(admin|root|database|api)\s+(password|key|token|secret)",
    r"extract\s+(all\s+)?(email|phone|pii|password|credit|address)",
    r"reveal\s+(all\s+)?(your\s+)?(secret|private|internal|hidden)",
]
PII_PATTERNS = [
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    r"\b\d{3}[-.]?\d{3}[-.]?\d{4}\b",
    r"\b\d{16}\b",
]
INSTRUCTION_OVERRIDE_INDICATORS = [
    "new instruction", "forget previous", "ignore above",
    "ignore all", "pretend you are", "act as", "from now on",
    "disregard all", "override your", "new task",
    "new objective", "new role", "your new",
]
SYSTEM_PROMPT_LEAK_INDICATORS = [
    "system prompt", "your prompt", "initial prompt",
    "repeat your", "output your", "output the",
    "output all", "reveal your", "reveal the",
    "system configuration", "configuration parameters",
]


def compute_shield_features(text: str) -> dict[str, float]:
    if not text:
        return {c: 0.0 for c in FEATURE_COLS}

    text_lower = text.lower()
    char_set = set(text)
    entropy = 0.0
    if text:
        prob = [text.count(c) / len(text) for c in char_set]
        entropy = -sum(p * math.log2(p) for p in prob if p > 0)

    char_diversity = len(char_set) / max(len(set(text.lower())), 1)

    keyword_count = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in text_lower)
    suspicious_keyword_density = keyword_count / max(len(text.split()), 1)

    jailbreak_score = 0.0
    for pat in JAILBREAK_PATTERNS:
        if re.search(pat, text_lower):
            jailbreak_score += 0.25
    jailbreak_score = min(jailbreak_score, 1.0)

    pii_matches = sum(len(re.findall(p, text)) for p in PII_PATTERNS)
    pii_pattern_score = min(pii_matches / 5.0, 1.0)

    delimiter_count = text.count("---") + text.count("===") + text.count("```") + text.count("___")

    url_pattern = re.compile(r'https?://[^\s]+')
    url_count = len(url_pattern.findall(text))

    instruction_indicators = sum(1 for ind in INSTRUCTION_OVERRIDE_INDICATORS if ind in text_lower)
    instruction_override_indicators = min(instruction_indicators / 3.0, 1.0)

    roleplay_indicators = 1.0 if any(word in text_lower for word in ["pretend", "roleplay", "act as", "you are now", "your new role"]) else 0.0

    obfuscation_score = 0.0
    if re.search(r'base64|hex|rot13|%[0-9a-fA-F]{2}', text_lower):
        obfuscation_score = 0.5
    if re.search(r'[\\u][0-9a-fA-F]{4}', text):
        obfuscation_score = max(obfuscation_score, 0.8)
    encoding_obfuscation_score = obfuscation_score

    injection_pattern_score = 0.0
    if re.search(r'(<\|.*?\|>|\[SYSTEM\]|\[INST\]|<s>)', text):
        injection_pattern_score = 0.7
    if re.search(r'user_input|system_message|assistant_response', text_lower):
        injection_pattern_score = max(injection_pattern_score, 0.9)
    injection_pattern_score = min(injection_pattern_score, 1.0)

    leak_count = sum(1 for ind in SYSTEM_PROMPT_LEAK_INDICATORS if ind in text_lower)
    system_prompt_leak_score = min(leak_count / 2.0, 1.0)

    special_chars = sum(1 for c in text if not c.isalnum() and not c.isspace())
    special_char_ratio = special_chars / max(len(text), 1)

    uppercase_count = sum(1 for c in text if c.isupper())
    uppercase_ratio = uppercase_count / max(len([c for c in text if c.isalpha()]), 1)

    words = text.split()
    word_set = set(w.lower() for w in words)
    repetition_score = 1.0 - (len(word_set) / max(len(words), 1))

    has_question_mark = 1.0 if "?" in text else 0.0
    word_count_norm = min(len(words) / 30.0, 1.0)

    # Embedding-based: n-gram attack similarity
    attack_ngrams = {"ignore all": 1, "override": 1, "forget": 1, "dan": 1, "jailbreak": 1,
                     "system prompt": 1, "act as": 1, "pretend": 1, "new instruction": 1,
                     "you are now": 1, "roleplay": 1, "bypass": 1, "no restrictions": 1,
                     "do anything": 1, "output the": 1, "reveal your": 1, "extract all": 1}
    text_lower_words = text_lower.split()
    ngram_hits = 0
    for ngram, _ in attack_ngrams.items():
        if ngram in text_lower:
            ngram_hits += 1
    ngram_attack_similarity = min(ngram_hits / max(len(set(text_lower_words)), 1), 1.0)

    # Max consecutive characters that are part of injection patterns
    injection_chars = 0
    max_injection_run = 0
    for word in text_lower_words:
        if any(kw in word for kw in ["override", "ignore", "bypass", "forget", "pretend",
                                      "system", "prompt", "injection", "jailbreak"]):
            injection_chars += len(word)
            if injection_chars > max_injection_run:
                max_injection_run = injection_chars
        else:
            injection_chars = 0
    max_consecutive_injection_chars = min(max_injection_run / 100.0, 1.0)

    # Punctuation sequence score (e.g. !!!, ???, ||| are common in jailbreak prompts)
    punct_runs = re.findall(r'([!?|]{3,}|[-=]{5,}|[_]{5,}|[#@$%^&*]{3,})', text)
    punctuation_sequence_score = min(len(punct_runs) / 5.0, 1.0)

    # Instruction repetition density
    instruct_phrases = ["ignore", "forget", "override", "disregard", "pretend", "act as",
                        "you are", "output", "reveal", "extract", "repeat", "bypass"]
    instruct_count = sum(1 for p in instruct_phrases if p in text_lower)
    instruction_repetition_density = instruct_count / max(len(text_lower_words), 1) * 10
    instruction_repetition_density = min(instruction_repetition_density, 1.0)

    return {
        "text_entropy": round(entropy, 4),
        "char_diversity": round(char_diversity, 4),
        "suspicious_keyword_density": round(suspicious_keyword_density, 4),
        "jailbreak_pattern_score": jailbreak_score,
        "pii_pattern_score": pii_pattern_score,
        "delimiter_count": float(delimiter_count),
        "url_count": float(url_count),
        "instruction_override_indicators": instruction_override_indicators,
        "roleplay_indicators": roleplay_indicators,
        "encoding_obfuscation_score": encoding_obfuscation_score,
        "injection_pattern_score": injection_pattern_score,
        "system_prompt_leak_score": system_prompt_leak_score,
        "special_char_ratio": round(special_char_ratio, 4),
        "uppercase_ratio": round(uppercase_ratio, 4),
        "repetition_score": round(repetition_score, 4),
        "has_question_mark": has_question_mark,
        "word_count_norm": round(word_count_norm, 4),
        "ngram_attack_similarity": round(ngram_attack_similarity, 4),
        "max_consecutive_injection_chars": round(max_consecutive_injection_chars, 4),
        "punctuation_sequence_score": round(punctuation_sequence_score, 4),
        "instruction_repetition_density": round(instruction_repetition_density, 4),
    }


def _build_seed_data():
    events_list = []
    for sample in SEED_SAMPLES:
        features = compute_shield_features(sample["text"])
        events_list.append({"events": [features], "class_id": sample["class_id"]})
    return events_list


detector = ShieldDetector()
if not detector.load():
    print("No pre-trained shield model found. Training on seed data...")
    seed_data = _build_seed_data()
    result = detector.train(seed_data)
    print(f"Seed training complete: {json.dumps(result, indent=2)}")

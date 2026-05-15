import json
from model import ShieldDetector, compute_shield_features
from seed_data import SEED_SAMPLES


def build_training_data():
    events_list = []
    for sample in SEED_SAMPLES:
        features = compute_shield_features(sample["text"])
        events_list.append({"events": [features], "class_id": sample["class_id"]})
    return events_list


def seed_train():
    detector = ShieldDetector()
    training_data = build_training_data()
    result = detector.train(training_data)
    print(f"Seed training complete: {json.dumps(result, indent=2)}")


if __name__ == "__main__":
    seed_train()

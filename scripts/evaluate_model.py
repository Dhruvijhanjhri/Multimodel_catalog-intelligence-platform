from pathlib import Path
from datetime import datetime, timezone
import csv
import json

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_DIR = PROJECT_ROOT / "embeddings"
REPORT_DIR = PROJECT_ROOT / "reports" / "model_evaluations"

CATEGORY_NAMES = [
    "Electronics_Accessories",
    "Fashion_Travel",
    "Footwear",
    "Furniture",
    "Hardware_HomeImprovement",
    "Home_Kitchen",
]

NUM_CLASSES = len(CATEGORY_NAMES)


class MultimodalClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, x):
        return self.network(x)


def load_split(split_name):

    image_embeddings = np.load(
        EMBEDDING_DIR / f"{split_name}_image_embeddings.npy"
    )

    text_embeddings = np.load(
        EMBEDDING_DIR / f"{split_name}_text_embeddings.npy"
    )

    labels = np.load(
        EMBEDDING_DIR / f"{split_name}_labels.npy"
    )

    if not (
        len(image_embeddings)
        == len(text_embeddings)
        == len(labels)
    ):
        raise ValueError(
            f"{split_name}: embedding and label lengths do not match"
        )

    if image_embeddings.shape[1] != 512 or text_embeddings.shape[1] != 512:
        raise ValueError(
            f"{split_name}: expected 512-dimensional embeddings"
        )

    if not np.isin(labels, range(NUM_CLASSES)).all():
        raise ValueError(
            f"{split_name}: unexpected category label found"
        )

    features = np.concatenate(
        [image_embeddings, text_embeddings],
        axis=1
    )

    X = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)

    return X, y


def evaluate_split(model, split_name, device):

    X, y = load_split(split_name)

    with torch.no_grad():
        outputs = model(X.to(device))
        predictions = outputs.argmax(dim=1).cpu().numpy()

    actual = y.numpy()

    accuracy = accuracy_score(actual, predictions)

    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            actual,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            actual,
            predictions,
            average="weighted",
            zero_division=0
        )
    )

    class_precision, class_recall, class_f1, support = (
        precision_recall_fscore_support(
            actual,
            predictions,
            labels=list(range(NUM_CLASSES)),
            average=None,
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=list(range(NUM_CLASSES))
    )

    per_class = []

    for index, category in enumerate(CATEGORY_NAMES):
        per_class.append({
            "category": category,
            "precision": float(class_precision[index]),
            "recall": float(class_recall[index]),
            "f1_score": float(class_f1[index]),
            "support": int(support[index])
        })

    return {
        "accuracy": float(accuracy),
        "correct": int((actual == predictions).sum()),
        "incorrect": int((actual != predictions).sum()),
        "total": int(len(actual)),
        "macro": {
            "precision": float(macro_precision),
            "recall": float(macro_recall),
            "f1_score": float(macro_f1)
        },
        "weighted": {
            "precision": float(weighted_precision),
            "recall": float(weighted_recall),
            "f1_score": float(weighted_f1)
        },
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_labels": CATEGORY_NAMES
    }


def save_csv_reports(report, run_directory):

    for split_name, metrics in report["splits"].items():

        per_class_path = (
            run_directory / f"{split_name}_per_class_metrics.csv"
        )

        with open(
            per_class_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "category",
                    "precision",
                    "recall",
                    "f1_score",
                    "support"
                ]
            )
            writer.writeheader()
            writer.writerows(metrics["per_class"])

        matrix_path = (
            run_directory / f"{split_name}_confusion_matrix.csv"
        )

        with open(
            matrix_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow(["Actual / Predicted"] + CATEGORY_NAMES)

            for category, row in zip(
                CATEGORY_NAMES,
                metrics["confusion_matrix"]
            ):
                writer.writerow([category] + row)


def evaluate_model(model_path):

    model_path = Path(model_path).resolve()

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = MultimodalClassifier().to(device)

    state_dict = torch.load(
        model_path,
        map_location=device
    )

    model.load_state_dict(state_dict)
    model.eval()

    timestamp = datetime.now(timezone.utc)
    report_id = timestamp.strftime("%Y%m%dT%H%M%SZ")

    report = {
        "report_id": report_id,
        "generated_at": timestamp.isoformat(),
        "model": {
            "name": "OpenCLIP + Multimodal Classifier",
            "architecture": "1024 -> 512 -> 256 -> 128 -> 6",
            "checkpoint": str(model_path.relative_to(PROJECT_ROOT)),
            "checkpoint_size_bytes": model_path.stat().st_size,
            "checkpoint_modified_at": datetime.fromtimestamp(
                model_path.stat().st_mtime,
                tz=timezone.utc
            ).isoformat(),
            "device": str(device),
            "classes": CATEGORY_NAMES
        },
        "evaluation_protocol": {
            "validation": "Model validation evaluation",
            "test": "Held-out test evaluation",
            "test_used_for_model_selection": False
        },
        "splits": {}
    }

    for split_name in ["validation", "test"]:
        report["splits"][split_name] = evaluate_split(
            model,
            split_name,
            device
        )

    run_directory = REPORT_DIR / report_id
    run_directory.mkdir(parents=True, exist_ok=False)

    report_path = run_directory / "report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    save_csv_reports(report, run_directory)

    latest_path = REPORT_DIR / "latest.json"

    with open(latest_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return report, report_path


if __name__ == "__main__":

    import sys

    if len(sys.argv) != 2:
        print(
            "Usage: python scripts/evaluate_model.py <model_path>"
        )
        raise SystemExit(1)

    model_path = Path(sys.argv[1])

    report, report_path = evaluate_model(model_path)

    print("\n" + "=" * 60)
    print("MULTIMODAL MODEL EVALUATION")
    print("=" * 60)

    print("Report ID:", report["report_id"])
    print("Checkpoint:", report["model"]["checkpoint"])
    print("Device:", report["model"]["device"])

    for split_name, metrics in report["splits"].items():

        print(f"\n{split_name.upper()} RESULTS")
        print("-" * 40)

        print(f"Accuracy          : {metrics['accuracy'] * 100:.2f}%")
        print(f"Precision (macro) : {metrics['macro']['precision'] * 100:.2f}%")
        print(f"Recall (macro)    : {metrics['macro']['recall'] * 100:.2f}%")
        print(f"F1 (macro)        : {metrics['macro']['f1_score'] * 100:.2f}%")
        print(f"Precision (weight): {metrics['weighted']['precision'] * 100:.2f}%")
        print(f"Recall (weight)   : {metrics['weighted']['recall'] * 100:.2f}%")
        print(f"F1 (weighted)     : {metrics['weighted']['f1_score'] * 100:.2f}%")
        print(f"Correct           : {metrics['correct']}")
        print(f"Incorrect         : {metrics['incorrect']}")
        print(f"Total             : {metrics['total']}")

    print("\nPER-CLASS METRICS")
    print("-" * 60)

    for item in report["splits"]["test"]["per_class"]:
        print(
            f"{item['category']:<30} "
            f"Precision: {item['precision'] * 100:6.2f}%  "
            f"Recall: {item['recall'] * 100:6.2f}%  "
            f"F1: {item['f1_score'] * 100:6.2f}%  "
            f"Support: {item['support']}"
        )

    print("\nReport saved:", report_path)
    print("Latest report:", REPORT_DIR / "latest.json")
    print("CSV reports saved:", report_path.parent)

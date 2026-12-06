from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EMBEDDING_DIR = PROJECT_ROOT / "embeddings"
ACTIVE_LEARNING_DIR = EMBEDDING_DIR / "active_learning"
ACTIVE_MODEL_PATH = PROJECT_ROOT / "models" / "multimodal_classifier.pt"

CANDIDATE_DIR = PROJECT_ROOT / "models" / "candidates"
CANDIDATE_VERSION = "multimodal_classifier_al_finetune_20261027"
CANDIDATE_PATH = CANDIDATE_DIR / f"{CANDIDATE_VERSION}.pt"

NUM_CLASSES = 6
FEATURE_DIM = 1024
BATCH_SIZE = 128
EPOCHS = 10
LEARNING_RATE = 0.00001
RANDOM_SEED = 42

EXPECTED_CLASS_IDS = set(range(NUM_CLASSES))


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
            nn.Linear(128, 6),
        )

    def forward(self, x):
        return self.network(x)


def load_split(split_name):
    image_path = EMBEDDING_DIR / f"{split_name}_image_embeddings.npy"
    text_path = EMBEDDING_DIR / f"{split_name}_text_embeddings.npy"
    labels_path = EMBEDDING_DIR / f"{split_name}_labels.npy"

    image_embeddings = np.load(image_path, mmap_mode="r")
    text_embeddings = np.load(text_path, mmap_mode="r")
    labels = np.load(labels_path, mmap_mode="r")

    if image_embeddings.ndim != 2 or image_embeddings.shape[1] != 512:
        raise ValueError(f"Unexpected image embedding shape: {image_embeddings.shape}")

    if text_embeddings.ndim != 2 or text_embeddings.shape[1] != 512:
        raise ValueError(f"Unexpected text embedding shape: {text_embeddings.shape}")

    if len(image_embeddings) != len(text_embeddings) or len(labels) != len(image_embeddings):
        raise ValueError(f"{split_name} embedding/label row counts do not match.")

    if len(labels) == 0:
        raise ValueError(f"{split_name} split is empty.")

    if not np.isfinite(image_embeddings).all() or not np.isfinite(text_embeddings).all():
        raise ValueError(f"{split_name} embeddings contain NaN or infinite values.")

    if not np.isin(labels, list(EXPECTED_CLASS_IDS)).all():
        raise ValueError(f"{split_name} contains invalid class IDs.")

    features = np.concatenate(
        [np.asarray(image_embeddings), np.asarray(text_embeddings)], axis=1
    )

    return (
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(np.asarray(labels).copy(), dtype=torch.long),
    )


def load_active_learning_data():
    image_path = ACTIVE_LEARNING_DIR / "active_learning_image_embeddings.npy"
    text_path = ACTIVE_LEARNING_DIR / "active_learning_text_embeddings.npy"
    labels_path = ACTIVE_LEARNING_DIR / "active_learning_labels.npy"

    image_embeddings = np.load(image_path)
    text_embeddings = np.load(text_path)
    labels = np.load(labels_path)

    if image_embeddings.ndim != 2 or image_embeddings.shape[1] != 512:
        raise ValueError(f"Unexpected active-learning image shape: {image_embeddings.shape}")

    if text_embeddings.ndim != 2 or text_embeddings.shape[1] != 512:
        raise ValueError(f"Unexpected active-learning text shape: {text_embeddings.shape}")

    if len(image_embeddings) != len(text_embeddings) or len(labels) != len(image_embeddings):
        raise ValueError("Active-learning embedding/label row counts do not match.")

    if len(labels) == 0:
        raise ValueError("No reviewed active-learning examples are available.")

    if not np.isfinite(image_embeddings).all() or not np.isfinite(text_embeddings).all():
        raise ValueError("Active-learning embeddings contain NaN or infinite values.")

    if not np.isin(labels, list(EXPECTED_CLASS_IDS)).all():
        raise ValueError("Active-learning data contains invalid class IDs.")

    features = np.concatenate(
        [image_embeddings, text_embeddings], axis=1
    )

    return (
        torch.tensor(features, dtype=torch.float32),
        torch.tensor(labels.copy(), dtype=torch.long),
    )


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)

            predictions = model(features).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total, correct, total


def main():
    if not ACTIVE_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Active model not found: {ACTIVE_MODEL_PATH}")

    # Never overwrite an existing candidate.
    if CANDIDATE_PATH.exists():
        raise FileExistsError(
            f"Candidate already exists: {CANDIDATE_PATH}\n"
            "Choose a new CANDIDATE_VERSION before running."
        )

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("-" * 60)
    print("Active-Learning Fine-Tuning Candidate")
    print("-" * 60)
    print("Device:", device)
    print("Starting checkpoint:", ACTIVE_MODEL_PATH)
    print("New candidate:", CANDIDATE_PATH)

    X_train, y_train = load_split("train")
    X_active, y_active = load_active_learning_data()
    X_val, y_val = load_split("validation")

    print("Original training samples:", len(y_train))
    print("Reviewed samples:", len(y_active))
    print("Validation samples:", len(y_val))
    print("Reviewed class counts:", {
        int(label): int(count)
        for label, count in zip(*np.unique(y_active.numpy(), return_counts=True))
    })

        # Keep all original training examples and give reviewed examples
    # a modestly higher sampling probability.
    X_combined = torch.cat([X_train, X_active], dim=0)
    y_combined = torch.cat([y_train, y_active], dim=0)

    sample_weights = torch.ones(len(y_combined), dtype=torch.double)

    # Reviewed examples receive a weight of 20, rather than 1.
    # This is intentionally modest because only three reviewed examples exist.
    sample_weights[len(y_train):] = 20.0

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(y_combined),
        replacement=True,
        generator=torch.Generator().manual_seed(RANDOM_SEED),
    )

    train_loader = DataLoader(
        TensorDataset(X_combined, y_combined),
        batch_size=BATCH_SIZE,
        sampler=sampler,
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = MultimodalClassifier().to(device)

    state_dict = torch.load(
        ACTIVE_MODEL_PATH,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state_dict, strict=True)

    initial_accuracy, initial_correct, initial_total = evaluate(
        model, val_loader, device
    )
    print(
        f"Initial validation accuracy: {initial_accuracy * 100:.4f}% "
        f"({initial_correct}/{initial_total})"
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )
    criterion = nn.CrossEntropyLoss()

    best_accuracy = initial_accuracy
    best_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    start = time.time()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        batches = 0

        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            batches += 1

        accuracy, correct, total = evaluate(model, val_loader, device)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Loss {total_loss / max(batches, 1):.5f} | "
            f"Validation {accuracy * 100:.4f}% "
            f"({correct}/{total})"
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    # Only create a candidate artifact if validation accuracy improves.
    if best_accuracy <= initial_accuracy:
        print()
        print("No validation improvement over the active model.")
        print("No candidate checkpoint was saved.")
        return

    CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, CANDIDATE_PATH)

    print("-" * 60)
    print("Fine-tuning finished")
    print(f"Initial validation accuracy: {initial_accuracy * 100:.4f}%")
    print(f"Best validation accuracy:   {best_accuracy * 100:.4f}%")
    print(f"Elapsed time: {(time.time() - start) / 60:.1f} minutes")
    print("Candidate saved:", CANDIDATE_PATH)
    print("The active model and registry were not changed.")


if __name__ == "__main__":
    main()


from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from ml_models.cnn_model import CNNModel
from ml_models.rnn_model import RNNModel
from ml_models.lstm_model import LSTMModel
from ml_models.gru_model import GRUModel


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "results" / "cnn_sequences"
OUTPUT_DIR = PROJECT_ROOT / "results" / "deep_learning"

SEQUENCE_PATH = DATA_DIR / "pose_sequences.npy"
METADATA_PATH = DATA_DIR / "sequence_metadata.csv"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# REPRODUCIBILITY
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    X = np.load(SEQUENCE_PATH)
    metadata = pd.read_csv(METADATA_PATH)

    if len(X) != len(metadata):
        raise ValueError("Sequences and metadata have different lengths.")

    print("Sequences shape:", X.shape)
    print("Metadata shape:", metadata.shape)

    return X.astype(np.float32), metadata


# ==========================================
# PREPARE DATA
# ==========================================

def prepare_data(X, metadata):

    labels = metadata["label"].astype(str).str.lower()

    label_mapping = {
        "good": 0,
        "bad": 1
    }

    if not set(labels.unique()).issubset(label_mapping):
        raise ValueError("Unexpected labels found.")

    y = labels.map(label_mapping).to_numpy(dtype=np.int64)

    splits = metadata["split"].astype(str).str.lower()

    train_mask = splits == "train"
    val_mask = splits.isin(["val", "validation"])
    test_mask = splits == "test"

    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise ValueError("Train, validation, or test split is empty.")

    X_train = X[train_mask]
    X_val = X[val_mask]
    X_test = X[test_mask]

    y_train = y[train_mask]
    y_val = y[val_mask]
    y_test = y[test_mask]

    # Normalize using training data only.
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std[std < 1e-6] = 1.0

    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    def make_loader(features, targets, shuffle=False):

        dataset = TensorDataset(
            torch.from_numpy(features.astype(np.float32)),
            torch.from_numpy(targets)
        )

        return DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=shuffle
        )

    loaders = {
        "train": make_loader(X_train, y_train, shuffle=True),
        "val": make_loader(X_val, y_val),
        "test": make_loader(X_test, y_test)
    }

    return loaders, mean, std


# ==========================================
# MODEL TRAINING
# ==========================================

def train_one_model(model, model_name, loaders):

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    best_state = None
    history = []

    for epoch in range(EPOCHS):

        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for inputs, targets in loaders["train"]:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, targets)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * targets.size(0)

            predictions = outputs.argmax(dim=1)

            train_correct += (predictions == targets).sum().item()
            train_total += targets.size(0)

        train_loss /= train_total
        train_accuracy = train_correct / train_total

        # Validation
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for inputs, targets in loaders["val"]:

                inputs = inputs.to(DEVICE)
                targets = targets.to(DEVICE)

                outputs = model(inputs)

                loss = criterion(outputs, targets)

                val_loss += loss.item() * targets.size(0)

                predictions = outputs.argmax(dim=1)

                val_correct += (predictions == targets).sum().item()
                val_total += targets.size(0)

        val_loss /= val_total
        val_accuracy = val_correct / val_total

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy
        })

        print(
            f"{model_name} | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError(f"No best model saved for {model_name}")

    model.load_state_dict(best_state)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(
        model.state_dict(),
        OUTPUT_DIR / f"{model_name.lower()}_best.pth"
    )

    pd.DataFrame(history).to_csv(
        OUTPUT_DIR / f"{model_name.lower()}_history.csv",
        index=False
    )

    return model


# ==========================================
# MAIN
# ==========================================

def main():

    print("Device:", DEVICE)

    X, metadata = load_data()

    loaders, mean, std = prepare_data(X, metadata)

    models = {
        "CNN": CNNModel(),
        "RNN": RNNModel(),
        "LSTM": LSTMModel(),
        "GRU": GRUModel()
    }

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        train_one_model(
            model,
            model_name,
            loaders
        )

    np.savez(
        OUTPUT_DIR / "normalization_stats.npz",
        mean=mean,
        std=std
    )

    print("\nAll models trained successfully.")


if __name__ == "__main__":
    main()

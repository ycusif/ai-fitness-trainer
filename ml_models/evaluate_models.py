
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from ml_models.cnn_model import CNNModel
from ml_models.rnn_model import RNNModel
from ml_models.lstm_model import LSTMModel
from ml_models.gru_model import GRUModel
from ml_models.transformer_model import TransformerModel


# ==========================================
# PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "results" / "cnn_sequences"
MODEL_DIR = PROJECT_ROOT / "results" / "deep_learning"

OUTPUT_DIR = MODEL_DIR / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# SETTINGS
# ==========================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 16

LABEL_MAP = {
    "good": 0,
    "bad": 1
}


# ==========================================
# LOAD TEST DATA
# ==========================================

print("Loading test data...")

X = np.load(DATA_DIR / "pose_sequences.npy")
metadata = pd.read_csv(DATA_DIR / "sequence_metadata.csv")

labels = metadata["label"].astype(str).str.lower().map(LABEL_MAP)

if labels.isna().any():
    raise ValueError("Unexpected labels found in metadata.")

labels = labels.to_numpy(dtype=np.int64)

splits = metadata["split"].astype(str).str.lower()
test_mask = splits == "test"

X_test = X[test_mask]
y_test = labels[test_mask]

print("Test samples:", len(X_test))
print("Device:", DEVICE)


# ==========================================
# LOAD NORMALIZATION PARAMETERS
# ==========================================

stats = np.load(MODEL_DIR / "normalization_stats.npz")

mean = stats["mean"]
std = stats["std"]

X_test = (X_test - mean) / (std + 1e-8)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

test_dataset = TensorDataset(X_test, y_test_tensor)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==========================================
# MODELS
# ==========================================

models = {
    "CNN": CNNModel(),
    "RNN": RNNModel(),
    "LSTM": LSTMModel(),
    "GRU": GRUModel(),
    "Transformer": TransformerModel()
}


# ==========================================
# EVALUATION
# ==========================================

results = []

for model_name, model in models.items():

    print(f"\nEvaluating {model_name}...")

    model_path = MODEL_DIR / f"{model_name.lower()}_best.pth"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {model_path}"
        )

    model.load_state_dict(
        torch.load(model_path, map_location=DEVICE)
    )

    model.to(DEVICE)
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for sequences, labels_batch in test_loader:

            sequences = sequences.to(DEVICE)

            outputs = model(sequences)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels_batch.numpy())

    accuracy = accuracy_score(all_labels, all_predictions)

    precision = precision_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        all_predictions,
        zero_division=0
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )

    print(f"\n{model_name} Results:")
    print(f"Accuracy:   {accuracy:.4f}")
    print(f"Precision:  {precision:.4f}")
    print(f"Recall:     {recall:.4f}")
    print(f"F1-score:   {f1:.4f}")
    print(f"Macro F1:   {macro_f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=[0, 1],
            target_names=["Good", "Bad"],
            zero_division=0
        )
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "Macro F1": macro_f1
    })

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Good", "Actual Bad"],
        columns=["Predicted Good", "Predicted Bad"]
    )

    cm_df.to_csv(
        OUTPUT_DIR / f"{model_name.lower()}_confusion_matrix.csv"
    )


# ==========================================
# SAVE COMPARISON RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "test_metrics.csv",
    index=False
)

print("\nFinal Model Comparison:")
print(results_df.to_string(index=False))

print("\nEvaluation completed successfully!")
print("Results saved in:", OUTPUT_DIR)

"""Compare all trained models on the held-out test set.

Run from the project root, after training and evaluating the deep models:

    python -m ml_models.train_models
    python -m ml_models.train_transformer
    python -m ml_models.evaluate_models
    python -m ml_models.compare_models

Reads:
    results/deep_learning/evaluation/test_metrics.csv   (CNN, RNN, LSTM, GRU, Transformer)
    results/test_evaluation/test_metrics.json           (Random Forest baseline, optional)

Writes:
    results/model_comparison.csv
    results/model_comparison.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DL_METRICS_PATH = PROJECT_ROOT / "results" / "deep_learning" / "evaluation" / "test_metrics.csv"
RF_METRICS_PATH = PROJECT_ROOT / "results" / "test_evaluation" / "test_metrics.json"

OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_CSV = OUTPUT_DIR / "model_comparison.csv"
OUTPUT_PNG = OUTPUT_DIR / "model_comparison.png"

METRICS = ["Accuracy", "Precision", "Recall", "F1-Score", "Macro F1"]


def load_deep_learning_results():
    if not DL_METRICS_PATH.exists():
        raise FileNotFoundError(
            f"{DL_METRICS_PATH} not found. Run ml_models.evaluate_models first."
        )
    return pd.read_csv(DL_METRICS_PATH)


def load_random_forest_row():
    """Return the Random Forest baseline as a row, or None if not available."""
    if not RF_METRICS_PATH.exists():
        return None

    with open(RF_METRICS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    metrics = data["metrics"]
    report = data["classification_report"]

    # The DL scripts treat "Bad Form" as the positive class (label 1),
    # so precision / recall / F1 are taken from that class for a fair comparison.
    bad = report["Bad Form"]

    return {
        "Model": "Random Forest",
        "Accuracy": metrics["accuracy"],
        "Precision": bad["precision"],
        "Recall": bad["recall"],
        "F1-Score": bad["f1-score"],
        "Macro F1": metrics["f1_macro"],
    }


def plot_comparison(df):
    ax = df.set_index("Model")[["Accuracy", "Macro F1"]].plot(
        kind="bar", figsize=(9, 5), rot=0
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on held-out test set")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance level")
    ax.legend()

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=2, fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=150)
    plt.close()


def main():
    df = load_deep_learning_results()

    rf_row = load_random_forest_row()
    if rf_row is not None:
        df = pd.concat([pd.DataFrame([rf_row]), df], ignore_index=True)
    else:
        print("Random Forest metrics not found, comparing deep models only.")

    df = df[["Model"] + METRICS].sort_values("Macro F1", ascending=False)
    df = df.reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    plot_comparison(df)

    print("\nModel comparison (sorted by Macro F1):\n")
    print(df.round(4).to_string(index=False))

    best = df.iloc[0]
    print(f"\nBest model: {best['Model']} (Macro F1 = {best['Macro F1']:.4f})")
    print(f"Saved table: {OUTPUT_CSV}")
    print(f"Saved chart: {OUTPUT_PNG}")


if __name__ == "__main__":
    main()

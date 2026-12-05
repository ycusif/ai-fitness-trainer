
from ml_models.train_models import (
    load_data,
    prepare_data,
    train_one_model,
    DEVICE,
    OUTPUT_DIR
)

from ml_models.transformer_model import TransformerModel


def main():

    print("Device:", DEVICE)

    # Load the same dataset
    X, metadata = load_data()

    # Use the same train/validation/test splits
    loaders, mean, std = prepare_data(X, metadata)

    # Create Transformer
    model = TransformerModel()

    print("\nTraining Transformer...")

    train_one_model(
        model,
        "Transformer",
        loaders
    )

    print("\nTransformer training completed successfully.")


if __name__ == "__main__":
    main()

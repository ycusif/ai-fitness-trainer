
import torch
import torch.nn as nn


class TransformerModel(nn.Module):

    def __init__(
        self,
        input_size=132,
        hidden_size=128,
        num_heads=4,
        num_layers=2,
        num_classes=2,
        dropout=0.3
    ):
        super().__init__()

        # Project input features into Transformer dimension
        self.input_projection = nn.Linear(
            input_size,
            hidden_size
        )

        # Learnable positional encoding
        self.positional_encoding = nn.Parameter(
            torch.randn(1, 60, hidden_size) * 0.02
        )

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        # Input shape: (batch, 60, 132)
        x = self.input_projection(x)

        # Add positional information
        x = x + self.positional_encoding

        # Transformer processing
        x = self.transformer(x)

        # Temporal average pooling
        x = x.mean(dim=1)

        # Classification
        output = self.classifier(x)

        return output

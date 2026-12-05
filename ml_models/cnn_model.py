
import torch
import torch.nn as nn


class CNNModel(nn.Module):

    def __init__(self, input_features=132, num_classes=2):
        super(CNNModel, self).__init__()

        self.conv_layers = nn.Sequential(

            nn.Conv1d(
                in_channels=input_features,
                out_channels=64,
                kernel_size=5,
                padding=2
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        # Input: (batch, sequence, features)
        # Conv1D expects: (batch, features, sequence)

        x = x.transpose(1, 2)

        x = self.conv_layers(x)

        x = self.classifier(x)

        return x

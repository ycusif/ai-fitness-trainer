
import torch
import torch.nn as nn


class RNNModel(nn.Module):

    def __init__(
        self,
        input_features=132,
        hidden_size=64,
        num_layers=2,
        num_classes=2
    ):
        super(RNNModel, self).__init__()

        self.rnn = nn.RNN(
            input_size=input_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            nonlinearity="tanh",
            dropout=0.2
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):

        # Input: (batch, sequence, features)

        output, hidden = self.rnn(x)

        # Get the output of the last time step
        last_output = output[:, -1, :]

        return self.classifier(last_output)

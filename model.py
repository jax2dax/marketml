"""
model.py
---------
The neural network. Built in PyTorch so every layer is explicit and visible
-- no black box. This is a feed-forward classifier that takes an 11-feature
vector (one row from features.py) and predicts one of 3 classes:
    0 -> Take-Profit hit (label 1 from triple barrier)
    1 -> Time expired,  no clear move (label 0)
    2 -> Stop-Loss hit   (label -1)

ARCHITECTURE (this is the part you wanted to see):

    Input:  11 features (log_return, volatility x3, volume_zscore,
                          momentum x3, rsi_14, hl_range, close_position)
        |
        v
    [ Linear Layer 1 ]   11  -> 64 neurons
        |
    [ ReLU activation ]         adds non-linearity
        |
    [ Dropout 0.3 ]              randomly zeroes 30% of neurons during
                                  training to prevent overfitting to noise
        |
        v
    [ Linear Layer 2 ]   64  -> 32 neurons
        |
    [ ReLU activation ]
        |
    [ Dropout 0.3 ]
        |
        v
    [ Linear Layer 3 ]   32  -> 3 neurons (one per class)
        |
    [ Softmax ]                  converts to probabilities that sum to 1
        |
        v
    Output: [P(take-profit), P(time-out), P(stop-loss)]

This is intentionally small and shallow. Financial tabular data is noisy
and low-signal -- a huge deep network will just memorize noise (overfit)
faster than it finds real structure. Small networks + heavy regularization
(dropout) generalize better here, which is also why the roadmap you were
given recommends trying XGBoost before this at all.
"""

import torch
import torch.nn as nn


class TradingNet(nn.Module):
    def __init__(self, input_dim: int = 11, hidden1: int = 64, hidden2: int = 32, num_classes: int = 3):
        super().__init__()

        # --- Layer 1: input features -> 64 hidden neurons ---
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.3)

        # --- Layer 2: 64 -> 32 hidden neurons ---
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(0.3)

        # --- Layer 3: 32 -> 3 output classes ---
        self.fc3 = nn.Linear(hidden2, num_classes)
        # Softmax is applied via loss function (CrossEntropyLoss) during
        # training for numerical stability, and manually at inference time.

    def forward(self, x):
        x = self.dropout1(self.relu1(self.fc1(x)))
        x = self.dropout2(self.relu2(self.fc2(x)))
        logits = self.fc3(x)
        return logits  # raw scores; softmax applied outside during inference


def predict_probabilities(model: TradingNet, x: torch.Tensor) -> torch.Tensor:
    """Run inference and convert raw logits to class probabilities."""
    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
    return probs


if __name__ == "__main__":
    # Quick architecture sanity check -- prints layer shapes and param count.
    model = TradingNet(input_dim=11)
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal trainable parameters: {total_params:,}")

    # Dummy forward pass to confirm shapes line up.
    dummy_input = torch.randn(5, 11)  # batch of 5 samples, 11 features each
    output = model(dummy_input)
    print(f"Output shape: {output.shape}  (batch_size=5, num_classes=3)")
"""Bidirectional LSTM forecaster. Reads each sequence in both directions; good when future context matters during training."""
import torch
import torch.nn as nn

framework = "pytorch"
model_type = ""
main_class = "BidirectionalLSTMForecaster"
category = "time_series_forecasting"
batch_size = 512
num_feature_points = 9
sequence_length = 60
forecast_horizon = 1


class BidirectionalLSTMForecaster(nn.Module):
    def __init__(self, input_size=num_feature_points, hidden_size=128, num_layers=2, dropout=0.2):
        super(BidirectionalLSTMForecaster, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True
        )
        # Bidirectional LSTM outputs 2 * hidden_size
        self.fc1 = nn.Linear(hidden_size * 2, 64)
        self.fc2 = nn.Linear(64, forecast_horizon)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Input shape: (batch_size, sequence_length, input_size)
        lstm_out, _ = self.lstm(x)
        # Each direction's output once it has read the whole sequence: the last
        # step of the forward one, the first step of the backward one.
        forward_out = lstm_out[:, -1, :self.hidden_size]
        backward_out = lstm_out[:, 0, self.hidden_size:]
        x = self.relu(self.fc1(torch.cat([forward_out, backward_out], dim=1)))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

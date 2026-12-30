"""Dense encoder for tabular classification. Lighter than the LSTM template; a good first model."""
import torch
import torch.nn as nn

framework = "pytorch"
model_type = ""
main_class = "SimpleRNN"
batch_size = 4096
output_classes = 5
num_feature_points = 50
category = "tabular_classification"

class SimpleRNN(nn.Module):
    def __init__(self, input_size=num_feature_points, hidden_size=128):
        super(SimpleRNN, self).__init__()
        # A dense encoder, not a recurrence: a table row is one observation, so
        # there is no axis to recur over. Over a length-1 sequence an nn.RNN
        # computes this same tanh(Wx + b) and never uses its recurrent weights.
        self.encoder = nn.Linear(input_size, hidden_size)
        self.tanh = nn.Tanh()
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, output_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = torch.nan_to_num(x)
        x = self.tanh(self.encoder(x))  # (B, F) -> (B, hidden)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

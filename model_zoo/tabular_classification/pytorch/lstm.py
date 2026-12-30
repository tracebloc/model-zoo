"""Two-layer dense encoder for tabular classification. The heavier of the two baselines; pick it when the rows are rich."""
import torch
import torch.nn as nn

framework = "pytorch"
model_type = ""
main_class = "SimpleLSTM"
batch_size = 4096
output_classes = 5
num_feature_points = 50
category = "tabular_classification"

class SimpleLSTM(nn.Module):
    def __init__(self, input_size=num_feature_points, hidden_size=128):
        super(SimpleLSTM, self).__init__()
        # A dense encoder, not a recurrence: a table row is one observation, so
        # there is no axis to recur over. Over a length-1 sequence an nn.LSTM
        # reduces to gates on x alone and never uses its recurrent weights.
        # Two layers keep this the wider of the two tabular baselines.
        self.encoder = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, output_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = torch.nan_to_num(x)
        x = self.encoder(x)  # (B, F) -> (B, hidden)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

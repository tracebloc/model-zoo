"""Simple RNN for tabular regression. For short sequential data."""
import torch.nn as nn

framework = "pytorch"
model_type = ""
main_class = "SimpleRNN"
batch_size = 512
output_classes = 1
category = "tabular_regression"
num_feature_points = 17


class SimpleRNN(nn.Module):
    def __init__(self, input_size=num_feature_points, hidden_size=128, num_layers=1):
        super(SimpleRNN, self).__init__()
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc1 = nn.Linear(hidden_size, 64)
        self.fc2 = nn.Linear(64, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        # (B, F) -> (B, 1, F): each row is its own length-1 sequence. A 2-D
        # input is read by nn.RNN as one UNBATCHED (seq_len, input_size)
        # sequence, which makes the rows of a batch its timesteps and a row's
        # output a function of the rows beside it.
        x = x.unsqueeze(1)
        out, _ = self.rnn(x)  # (B, 1, hidden)
        x = out[:, -1, :]  # (B, hidden): last timestep -> 2D for the (B, 1) head
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

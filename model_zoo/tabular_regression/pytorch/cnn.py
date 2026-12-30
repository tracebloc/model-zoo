"""1D CNN for tabular regression. Pick when feature order carries information."""
import torch
import torch.nn as nn

framework = "pytorch"
model_type = ""
main_class = "SimpleCNN"
batch_size = 512
output_classes = 1
category = "tabular_regression"
num_feature_points = 17


class SimpleCNN(nn.Module):
    def __init__(self, input_size=num_feature_points):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(
            in_channels=16, out_channels=32, kernel_size=3, padding=1
        )
        self.fc1 = nn.Linear(
            32 * input_size, 128
        )  # input_size is the total number of features
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = torch.nan_to_num(x)
        x = x.unsqueeze(
            1
        )  # Add a channell dimension for Conv1D (batch_size, channels, input_size)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = x.view(x.size(0), -1)  # Flatten before feeding into FC layers
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

"""Differentiable Spatial-to-Numerical Transform. End-to-end coordinate regression with heatmap inductive bias."""
import torch
import torch.nn as nn
import torch.nn.functional as F


# Configuration
framework = "pytorch"
model_type = ""
main_class = "KeypointDetectionModel"
image_size = 64
# Sized to train within the smallest client's memory: see tools/template_memory.py.
batch_size = 56
output_classes = 1
category = "keypoint_detection"
num_feature_points = 16


class KeypointDetectionModel(nn.Module):
    def __init__(self, num_feature_points=num_feature_points):
        super(KeypointDetectionModel, self).__init__()
        self.num_feature_points = num_feature_points
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1)

        # Every parameter is built here, from the declared image_size, so state_dict() has the
        # same keys and shapes before and after a forward pass. The averaging service builds
        # the model with no forward pass and refuses any edge weight key it cannot place.
        self.flattened_size = self.compute_flattened_size()
        self.coords_fc = nn.Linear(self.flattened_size, self.num_feature_points * 3)

    @staticmethod
    def compute_flattened_size():
        """Features per example after four 3x3 (padding 1) convs and four 2x2 max-pools."""
        side = image_size
        for _ in range(4):  # the convs keep the side, each pool halves it (floor)
            side //= 2
        return 256 * side * side

    def forward(self, x):
        # Feature extraction
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv4(x))
        x = F.max_pool2d(x, 2)

        # Flatten the features
        x_flat = torch.flatten(x, start_dim=1)

        # Calculate coordinates
        coords = self.coords_fc(x_flat)
        coords = coords.view(-1, self.num_feature_points, 3)  # Reshape to [batch_size, num_feature_points, 2]

        return coords

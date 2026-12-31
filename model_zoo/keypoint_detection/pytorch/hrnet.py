"""HRNet small: four 3x3 convolutions at full input resolution, averaged over the image, then one linear layer that predicts x, y and visibility per keypoint, ~1.6M params. Pick for a small first direct-regression model.

Not the published HRNet (Sun et al., CVPR 2019), whose usual pose model has about
28.5 million weights: this one has a single branch, no parallel resolutions and no
pretrained weights, so do not expect that network's accuracy.
"""
import torch
import torch.nn as nn

# Configuration
framework = "pytorch"
model_type = ""
main_class = "HRNetKeypointDetection"
image_size = 64
# Sized to train within the smallest client's memory: see tools/template_memory.py.
batch_size = 56
output_classes = 1
category = "keypoint_detection"
num_feature_points = 16

class HRNetKeypointDetection(nn.Module):
    def __init__(self, num_feature_points: int = num_feature_points, input_channels: int = 3):
        super(HRNetKeypointDetection, self).__init__()
        self.num_feature_points = num_feature_points

        # Example HRNet-style backbone: Modify it to fit your specific needs
        self.backbone = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # Final layer to predict keypoint coordinates (x, y) and visibility (v)
        self.fc = nn.Linear(512, num_feature_points * 3)

    def forward(self, x: torch.Tensor):
        # Input shape: (batch_size, input_channels, height, width)
        batch_size = x.size(0)

        # Extract features using the HRNet-like backbone
        features = self.backbone(x)

        # Global Average Pooling to reduce the spatial dimensions
        pooled_features = nn.functional.adaptive_avg_pool2d(features, (1, 1)).view(
            batch_size, -1
        )

        # Final layer to get the keypoints and visibility
        keypoints = self.fc(pooled_features).view(batch_size, self.num_feature_points, 3)

        return keypoints

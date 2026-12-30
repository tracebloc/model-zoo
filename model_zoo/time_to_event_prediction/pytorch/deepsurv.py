"""DeepSurv: neural Cox proportional hazards model. Pick when you need non-linear hazard modeling."""
import torch
import torch.nn as nn

framework = "pytorch"
model_type = ""
main_method = "MyModel"
batch_size = 128
output_classes = 1
category = "time_to_event_prediction"
num_feature_points = 12


class MyModel(nn.Module):
    def __init__(self, num_feature_points=num_feature_points):
        super(MyModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(num_feature_points, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)  # Output: hazard/log-hazard
        )
        
    def forward(self, x):
        x = torch.nan_to_num(x)
        # Return shape (batch_size, 1) - don't squeeze to avoid scalar when batch_size=1
        return self.network(x)

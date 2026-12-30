"""DeepHit (AAAI 2018) network: a discrete-time survival head with no proportional-hazards form in the architecture. Pick it for a non-linear, bin-shaped hazard, trained under the platform's Cox loss.

The network predicts a probability mass over `num_durations` time bins and
returns one risk score per row, shape (B, 1): minus the expected bin, so an
earlier expected event scores higher. The platform trains every PyTorch
time-to-event template with the Cox partial likelihood on that score; the
DeepHit likelihood-plus-ranking loss is not used.
"""
import torch
import torch.nn as nn

framework = "pytorch"
model_type = ""
main_class = "MyModel"
license = "BSD-2-Clause"
batch_size = 256
output_classes = 1
category = "time_to_event_prediction"
num_feature_points = 12

_NUM_DURATIONS = 10


class MyModel(nn.Module):
    def __init__(self, num_feature_points=num_feature_points, num_durations=_NUM_DURATIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_feature_points, 64),
            nn.ReLU(),
            nn.LayerNorm(64),
            nn.Dropout(0.1),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.LayerNorm(64),
            nn.Dropout(0.1),
            nn.Linear(64, num_durations),
        )
        self.register_buffer("bins", torch.arange(num_durations, dtype=torch.float32), persistent=False)

    def forward(self, x):
        x = torch.nan_to_num(x)
        pmf = self.net(x).softmax(dim=-1)  # (B, num_durations)
        return -(pmf @ self.bins).unsqueeze(-1)  # (B, 1) risk: earlier expected bin, higher risk

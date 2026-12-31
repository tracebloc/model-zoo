"""Dynamic-DeepHit-style network: a GRU in front of a DeepHit-style discrete-time head. Pick it to compare a recurrent encoder with DeepHit on the same baseline table.

A table row has no time axis, so the GRU sees one step per subject: features that
change over time are not modelled. There is one output head, for one event type, so
competing risks are not modelled either.

The head predicts a probability mass over `num_durations` time bins and the model
returns one risk score per row, shape (B, 1): minus the expected bin. The platform
trains PyTorch time-to-event templates with the Cox partial likelihood on that score.
"""
import torch
import torch.nn as nn

framework = "pytorch"
model_type = ""
main_class = "MyModel"
license = "MIT"
batch_size = 128
output_classes = 1
category = "time_to_event_prediction"
num_feature_points = 12
sequence_length = 10

_NUM_DURATIONS = 10


class MyModel(nn.Module):
    def __init__(self, num_feature_points=num_feature_points,
                 num_durations=_NUM_DURATIONS, hidden=64):
        super().__init__()
        self.register_buffer("bins", torch.arange(num_durations, dtype=torch.float32), persistent=False)
        self.rnn = nn.GRU(num_feature_points, hidden, num_layers=1, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.cause_head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, num_durations),
        )

    def forward(self, x):
        x = torch.nan_to_num(x)
        # x: (B, T, F) longitudinal covariates; if a 2D tensor is passed, treat as T=1.
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h, _ = self.rnn(x)
        h_last = self.norm(h[:, -1])
        pmf = self.cause_head(h_last).softmax(dim=-1)  # (B, num_durations)
        return -(pmf @ self.bins).unsqueeze(-1)  # (B, 1) risk: earlier expected bin, higher risk

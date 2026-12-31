"""SurvTRACE-style transformer for survival: each feature is a token, and attention mixes them. One event type only, no competing risks. A deep-survival baseline alongside DeepSurv/DeepHit. LayerNorm only → federated-safe.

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

_NUM_DURATIONS = 10


class MyModel(nn.Module):
    def __init__(self, num_feature_points=num_feature_points,
                 num_durations=_NUM_DURATIONS, d_model=64, n_heads=4, n_layers=2):
        super().__init__()
        self.register_buffer("bins", torch.arange(num_durations, dtype=torch.float32), persistent=False)
        # Per-feature token embedding (numerical features only)
        self.feat_embed = nn.Linear(1, d_model)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, num_feature_points + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_durations)

    def forward(self, x):
        x = torch.nan_to_num(x)
        # x: (B, F)
        tok = self.feat_embed(x.unsqueeze(-1))  # (B, F, D)
        cls = self.cls.expand(x.size(0), -1, -1)
        h = torch.cat([cls, tok], dim=1) + self.pos
        h = self.encoder(h)
        pmf = self.head(self.norm(h[:, 0])).softmax(dim=-1)  # (B, num_durations)
        return -(pmf @ self.bins).unsqueeze(-1)  # (B, 1) risk: earlier expected bin, higher risk

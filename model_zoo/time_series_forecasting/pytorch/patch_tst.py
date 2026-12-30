"""PatchTST (ICLR 2023). Patches + channel-independence — the architecture that broke 'transformers don't work for time series'. Standard reference baseline in every 2025 forecasting paper."""
import torch.nn as nn
from transformers import PatchTSTConfig, PatchTSTForPrediction

framework = "pytorch"
model_type = ""
main_method = "MyModel"
license = "Apache-2.0"
category = "time_series_forecasting"
batch_size = 64
num_feature_points = 9
sequence_length = 96
forecast_horizon = 24


def _patch_length(sequence_length, longest):
    """The longest patch, at most `longest`, that divides the context window."""
    return max(d for d in range(1, min(longest, sequence_length) + 1) if sequence_length % d == 0)


class _ToTarget(nn.Module):
    """Returns the (B, forecast_horizon) forecast of the target column.

    The target is not one of the input channels, so a learned linear map
    reduces the model's per-channel forecasts to it.
    """

    def __init__(self, model, num_feature_points):
        super().__init__()
        self.model = model
        self.to_target = nn.Linear(num_feature_points, 1)

    def forward(self, past_values, *args, **kwargs):
        out = self.model(past_values=past_values).prediction_outputs  # (B, H, C)
        return self.to_target(out).squeeze(-1)


def MyModel(num_feature_points=num_feature_points,
            sequence_length=sequence_length,
            forecast_horizon=forecast_horizon):
    patch = _patch_length(sequence_length, 16)
    config = PatchTSTConfig(
        num_input_channels=num_feature_points,
        context_length=sequence_length,
        prediction_length=forecast_horizon,
        patch_length=patch,
        patch_stride=max(1, patch // 2),
        d_model=128,
        num_attention_heads=4,
        num_hidden_layers=3,
        ffn_dim=256,
        # PatchTSTConfig has no `dropout`; it ignores one without an error.
        positional_dropout=0.2,
        path_dropout=0.2,
        ff_dropout=0.2,
    )
    return _ToTarget(PatchTSTForPrediction(config), num_feature_points)

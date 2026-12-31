"""Every forecasting template passes the SDK's Trainable check at a dataset's shapes.

The platform's Trainable check sizes a template to the dataset by rewriting its
header, then runs the SDK's smoke training: ``TorchTimeSeriesForecaster``'s
batches of ``(B, sequence_length, num_feature_points)`` inputs and ``(B,
forecast_horizon)`` targets of the label column, forward, MSE, backward, step.
This runs that SDK code itself, not a copy of it, on every forecasting template
the index lists. A template that returns a model output object, or one forecast
per input channel, goes red here the way it did in the web app.

``SHAPES`` are the dataset widths the check is run at: the field test's dataset
(3 features, 96 steps, horizon 24) and the engine's default horizon of 1.
``H11`` names the templates that field test caught, so the test fails if they
leave the index instead of passing for lack of them.

Needs the SDK: like ``test_sdk_upload_from_clone.py`` it runs in the
``sdk-upload`` CI job (``MODEL_ZOO_SDK_UPLOAD=1``) and skips elsewhere. Locally::

    pip install -r .github/requirements/sdk.txt
    MODEL_ZOO_SDK_UPLOAD=1 pytest tests/test_forecasting_trainable.py
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import types

import pytest

if os.environ.get("MODEL_ZOO_SDK_UPLOAD") != "1":
    pytest.skip(
        "runs in the sdk-upload CI job (MODEL_ZOO_SDK_UPLOAD=1, SDK from "
        ".github/requirements/sdk.txt)",
        allow_module_level=True,
    )

import torch  # noqa: E402
from tracebloc.upload.torch_time_series_forecaster import (  # noqa: E402
    TorchTimeSeriesForecaster,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"
CATEGORY = "time_series_forecasting"

#: Dataset widths the Trainable check is run at.
SHAPES = {
    "field-test": {"num_feature_points": 3, "sequence_length": 96, "forecast_horizon": 24},
    "horizon-1": {"num_feature_points": 3, "sequence_length": 96, "forecast_horizon": 1},
}

#: The templates the 23 Dec field test found failing the check (finding H-11).
H11 = {
    f"{CATEGORY}/pytorch/patch_tst",
    f"{CATEGORY}/pytorch/tft",
    f"{CATEGORY}/pytorch/itransformer",
}

#: Templates pinned to one feature on purpose: each must be refused, at every shape,
#: with the SDK's error for a forecast per input channel. Strict.
#: TimesFM is univariate: it returns one forecast per input channel.
FIXED_WIDTH = {f"{CATEGORY}/pytorch/timesfm"}


def sdk_refuses_a_forecast_per_channel(shape: str) -> pytest.RaisesExc:
    """The SDK's refusal of a ``(B, H, N)`` output at ``shape``, message included,
    so an unrelated ``ValueError`` does not pass for it."""
    horizon = SHAPES[shape]["forecast_horizon"]
    channels = SHAPES[shape]["num_feature_points"]
    return pytest.RaisesExc(
        ValueError,
        match=rf"output shape \((\d+), {horizon}, {channels}\) does not match "
        rf"the expected forecast shape \(\1, {horizon}\)",
    )


def _rows() -> list[dict]:
    rows = json.loads((ZOO / "index.v1.json").read_text(encoding="utf-8"))["templates"]
    return sorted(
        (r for r in rows if r.get("framework") == "pytorch" and r.get("category") == CATEGORY),
        key=lambda r: r["id"],
    )


def _params() -> list:
    params = []
    for row in _rows():
        for shape in SHAPES:
            marks = []
            if row["id"] in FIXED_WIDTH:
                refusal = sdk_refuses_a_forecast_per_channel(shape)
                marks.append(pytest.mark.xfail(raises=refusal, strict=True, reason="FIXED_WIDTH"))
            params.append(pytest.param(row["id"], shape, id=f"{row['id']}@{shape}", marks=marks))
    return params


def load_at(path: pathlib.Path, widths: dict) -> types.ModuleType:
    """Exec a template with its header rewritten to ``widths``, each rewrite checked.

    A dataset may match a template's defaults, so unlike ``test_template_any_width``
    a width equal to the declared one is allowed.
    """
    source = path.read_text(encoding="utf-8")
    for field, value in widths.items():
        pattern = re.compile(rf"^{field}\s*=\s*\d+[ \t]*$", re.MULTILINE)
        source, count = pattern.subn(f"{field} = {value}", source)
        assert count == 1, f"{path.name}: rewriting {field} applied {count} times"
    module = types.ModuleType(re.sub(r"\W", "_", f"trainable_{path.stem}"))
    module.__file__ = str(path)
    sys.path.insert(0, str(path.parent))
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    finally:
        sys.path.remove(str(path.parent))
    for field, value in widths.items():
        assert getattr(module, field) == value, f"{path.name}: {field} did not take the rewrite"
    return module


def trainable_check(path: pathlib.Path, widths: dict) -> None:
    """The SDK's forecasting smoke training on the template rewritten to ``widths``.

    The SDK refuses a wrong number of values and reshapes the rest, so each forward
    is also held to the exact ``(B, forecast_horizon)`` tensor the engine trains on.
    """
    module = load_at(path, widths)
    entry = getattr(module, "main_class", None) or module.main_method
    model = getattr(module, entry)()
    seen = []

    def _record(_module, inputs, output):
        seen.append((inputs[0].shape[0], output))

    model.register_forward_hook(_record)
    handler = TorchTimeSeriesForecaster.__new__(TorchTimeSeriesForecaster)
    handler.model = model
    handler.device = torch.device("cpu")
    handler.category = module.category
    handler.batch_size = module.batch_size
    handler.num_feature_points = module.num_feature_points
    handler.sequence_length = module.sequence_length
    handler.forecast_horizon = module.forecast_horizon
    torch.manual_seed(0)
    handler._smoke_train(False, None)
    assert seen, f"{path.name}: the smoke training ran no forward pass"
    for rows, output in seen:
        want = (rows, module.forecast_horizon)
        assert isinstance(output, torch.Tensor) and tuple(output.shape) == want, (
            f"{path.name}: forward returns {getattr(output, 'shape', type(output).__name__)}; "
            f"the engine trains on {want}, the label column's forecast"
        )


def test_the_index_lists_the_h11_templates() -> None:
    ids = {r["id"] for r in _rows()}
    assert H11 <= ids, f"the index no longer lists {sorted(H11 - ids)}"
    assert FIXED_WIDTH <= ids, f"FIXED_WIDTH names {sorted(FIXED_WIDTH - ids)}"


@pytest.mark.parametrize(("template", "shape"), _params())
def test_template_passes_the_trainable_check(template: str, shape: str) -> None:
    trainable_check(ZOO / f"{template}.py", SHAPES[shape])


_BROKEN = '''
import dataclasses
import torch
import torch.nn as nn

category = "time_series_forecasting"
main_class = "MyModel"
batch_size = 8
num_feature_points = 9
sequence_length = 12
forecast_horizon = 6


@dataclasses.dataclass
class PredictionOutput:
    prediction_outputs: torch.Tensor


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(sequence_length, forecast_horizon)

    def forward(self, x):
        out = self.head(x.transpose(1, 2)).transpose(1, 2)  # (B, H, N)
        return {ret}
'''


def _broken(tmp_path: pathlib.Path, ret: str) -> pathlib.Path:
    path = tmp_path / "template.py"
    path.write_text(_BROKEN.format(ret=ret), encoding="utf-8")
    return path


def test_guard_passes_a_template_that_forecasts_the_label(tmp_path) -> None:
    trainable_check(_broken(tmp_path, "out.mean(-1)"), SHAPES["field-test"])


def test_guard_rejects_a_model_output_object(tmp_path) -> None:
    # PatchTST before model-zoo#719: the Hugging Face output object, not its tensor.
    with pytest.raises(AttributeError, match="'PredictionOutput' object has no attribute 'dim'"):
        trainable_check(_broken(tmp_path, "PredictionOutput(out)"), SHAPES["field-test"])


@pytest.mark.parametrize("shape", SHAPES)
def test_guard_rejects_a_forecast_per_input_channel(tmp_path, shape: str) -> None:
    # TFT and iTransformer before model-zoo#719: (B, H, N), the field test's error.
    with sdk_refuses_a_forecast_per_channel(shape):
        trainable_check(_broken(tmp_path, "out"), SHAPES[shape])


def test_guard_rejects_an_output_the_sdk_reshapes(tmp_path) -> None:
    # (B, H, 1): the right number of values, so the SDK reshapes it and trains.
    with pytest.raises(AssertionError, match=r"returns torch.Size\(\[\d+, 24, 1\]\); the engine trains on"):
        trainable_check(_broken(tmp_path, "out.mean(-1, keepdim=True)"), SHAPES["field-test"])

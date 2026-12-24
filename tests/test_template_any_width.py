"""Every PyTorch template trains at a width other than the one its header declares.

The platform sizes a template to the dataset by rewriting its header
(``num_feature_points``, ``sequence_length``, ``forecast_horizon``,
``image_size``, ``output_classes``) and then calls the entry point with no
arguments. A layer that hard-codes the declared width (``nn.Linear(12, ...)``
under ``num_feature_points = 12``) builds and passes every test run at the
declared width, then fails on the first batch of a dataset of another width.

WHAT IS ASSERTED
----------------
* the templates are DERIVED from ``model_zoo/index.v1.json``: every pytorch row
  in a category of ``WIDTHS``, and zero rows is a failure;
* each header field of ``WIDTHS`` the template declares is rewritten in its
  source, the rewrite is checked to have applied, and the new value differs
  from the declared one;
* one train-mode forward pass on input of the new width returns the shape the
  platform's trainer for that category consumes: one risk score per row for
  time-to-event (Cox partial likelihood), ``(B, forecast_horizon)`` for
  forecasting (the ``label`` column, which is not an input channel),
  ``(B, output_classes)`` for classification and ``(B, 1)`` for regression;
* that trainer's loss on the output is finite and backpropagates.

``FIXED_WIDTH`` lists templates whose width is pinned on purpose, each strict:
one that starts passing goes red until its entry is removed.
``test_guard_*`` below break the check on purpose and show it going red.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"
INDEX = ZOO / "index.v1.json"
BATCH = 4

#: Per category, the header widths a template is rebuilt at: none is any template's default.
WIDTHS = {
    "time_to_event_prediction": {"num_feature_points": 6},
    "time_series_forecasting": {"num_feature_points": 3, "sequence_length": 25, "forecast_horizon": 2},
    "time_series_classification": {"num_feature_points": 3, "sequence_length": 25, "output_classes": 4},
    "tabular_classification": {"num_feature_points": 7, "output_classes": 3},
    "tabular_regression": {"num_feature_points": 7},
    "image_classification": {"image_size": 96, "output_classes": 5},
}

#: Templates whose width is pinned on purpose, and the error that shows it. Strict.
FIXED_WIDTH = {
    # Seed weights carry position embeddings for one resolution.
    "image_classification/pytorch/aimv2": RuntimeError,
    "image_classification/pytorch/eva_02": AssertionError,
    "image_classification/pytorch/hiera": RuntimeError,
    "image_classification/pytorch/siglip2": RuntimeError,
    "image_classification/pytorch/vit": ValueError,
    "image_classification/pytorch/vit_b_16": AssertionError,
    "image_classification/pytorch/vit_google": ValueError,
    # 7x7 windows at stride 32: the input side must be a multiple of 224.
    "image_classification/pytorch/maxvit": RuntimeError,
    # Univariate foundation model: it forecasts each input channel, so it trains on one.
    "time_series_forecasting/pytorch/timesfm": AssertionError,
}


def _rows() -> list[dict]:
    rows = json.loads(INDEX.read_text(encoding="utf-8"))["templates"]
    return [r for r in rows if r.get("framework") == "pytorch" and r.get("category") in WIDTHS]


def _params() -> list:
    params = []
    for row in _rows():
        marks = []
        fixed = FIXED_WIDTH.get(row["id"])
        if fixed is not None:
            marks.append(pytest.mark.xfail(raises=fixed, strict=True, reason="FIXED_WIDTH"))
        params.append(pytest.param(row, id=row["id"], marks=marks))
    return params


def load_at(path: pathlib.Path, widths: dict) -> tuple[types.ModuleType, dict]:
    """Exec a template with each header field of ``widths`` it declares rewritten.

    Returns the module and the fields rewritten; every rewrite is checked to
    have applied once and to change the declared value.
    """
    source = path.read_text(encoding="utf-8")
    applied = {}
    for field, value in widths.items():
        pattern = re.compile(rf"^{field}\s*=\s*(\d+)[ \t]*$", re.MULTILINE)
        found = pattern.findall(source)
        if not found:
            continue
        assert len(found) == 1, f"{path.name}: {field} is declared {len(found)} times"
        assert int(found[0]) != value, f"{path.name}: {field} = {value} is its default; pick another width"
        source, count = pattern.subn(f"{field} = {value}", source)
        assert count == 1, f"{path.name}: rewriting {field} applied {count} times"
        applied[field] = value
    module = types.ModuleType(re.sub(r"\W", "_", f"any_width_{path.stem}"))
    module.__file__ = str(path)
    sys.path.insert(0, str(path.parent))
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    finally:
        sys.path.remove(str(path.parent))
    for field, value in applied.items():
        assert getattr(module, field) == value, f"{path.name}: {field} did not take the rewrite"
    return module, applied


def _build(module):
    entry = getattr(module, "main_class", None) or module.main_method
    return getattr(module, entry)()


def _cox_loss(torch, risk, event, duration):
    """Cox partial likelihood, per event: the loss the platform trains time-to-event on."""
    order = torch.argsort(duration, descending=True)
    risk, event = risk[order], event[order]
    log_risk_set = torch.logcumsumexp(risk, dim=0)
    return -((risk - log_risk_set) * event).sum() / event.sum().clamp(min=1)


def assert_trains_at(torch, model, module, name: str) -> None:
    """One forward pass at the module's header widths, then its trainer's loss and backward."""
    category = module.category
    if category == "image_classification":
        size = module.image_size
        x = torch.rand(BATCH, getattr(module, "input_channels", 3), size, size)
    elif hasattr(module, "sequence_length") and category != "time_to_event_prediction":
        x = torch.randn(BATCH, module.sequence_length, module.num_feature_points)
    else:
        x = torch.randn(BATCH, module.num_feature_points)

    model.train()
    out = model(x)
    assert isinstance(out, torch.Tensor), f"{name}: forward returns {type(out).__name__}, not a tensor"

    if category == "time_to_event_prediction":
        assert tuple(out.shape) in {(BATCH,), (BATCH, 1)}, (
            f"{name}: output {tuple(out.shape)}; the Cox loss takes one risk score per row, ({BATCH}, 1)"
        )
        event = torch.tensor([1.0, 0.0, 1.0, 1.0])
        duration = torch.tensor([3.0, 1.0, 2.0, 5.0])
        loss = _cox_loss(torch, out.reshape(BATCH), event, duration)
    elif category == "time_series_forecasting":
        want = (BATCH, module.forecast_horizon)
        assert tuple(out.shape) == want, (
            f"{name}: output {tuple(out.shape)}; the trainer takes {want}, the label column's forecast"
        )
        loss = torch.nn.functional.mse_loss(out, torch.randn(want))
    elif category == "tabular_regression":
        assert tuple(out.shape) == (BATCH, 1), f"{name}: output {tuple(out.shape)}, want ({BATCH}, 1)"
        loss = torch.nn.functional.mse_loss(out, torch.randn(BATCH, 1))
    else:
        want = (BATCH, module.output_classes)
        assert tuple(out.shape) == want, f"{name}: output {tuple(out.shape)}, want {want}"
        target = torch.arange(BATCH) % module.output_classes
        loss = torch.nn.functional.cross_entropy(out, target)

    assert torch.isfinite(loss), f"{name}: loss is {loss.item()}"
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert any(g is not None for g in grads), f"{name}: the loss reached no parameter"


def test_index_has_templates_for_every_width_category() -> None:
    found = {r["category"] for r in _rows()}
    missing = sorted(set(WIDTHS) - found)
    assert not missing, f"{INDEX}: no pytorch template in {missing}"


def test_fixed_width_names_indexed_templates() -> None:
    ids = {r["id"] for r in _rows()}
    stale = sorted(set(FIXED_WIDTH) - ids)
    assert not stale, f"FIXED_WIDTH names templates the index does not have: {stale}"


@pytest.mark.parametrize("row", _params())
def test_template_trains_at_another_width(row: dict) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    selected = os.environ.get("MODEL_ZOO_FRAMEWORKS")
    if selected is not None and "pytorch" not in {s.strip() for s in selected.split(",")}:
        pytest.skip("MODEL_ZOO_FRAMEWORKS leaves pytorch templates to another job")
    path = ZOO / f"{row['id']}.py"
    module, applied = load_at(path, WIDTHS[row["category"]])
    assert applied, f"{row['id']}: declares none of {sorted(WIDTHS[row['category']])}"
    torch.manual_seed(0)
    assert_trains_at(torch, _build(module), module, row["id"])


_HARD_CODED = '''
import torch.nn as nn
category = "time_to_event_prediction"
main_class = "MyModel"
num_feature_points = 12


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear({width}, {out})

    def forward(self, x):
        return {ret}
'''


def _guard_template(tmp_path, width="num_feature_points", out="1", ret="self.fc(x)"):
    path = tmp_path / "template.py"
    path.write_text(_HARD_CODED.format(width=width, out=out, ret=ret), encoding="utf-8")
    return path


def test_guard_passes_a_template_that_reads_its_header(tmp_path) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    module, applied = load_at(_guard_template(tmp_path), WIDTHS["time_to_event_prediction"])
    assert applied == {"num_feature_points": 6}
    assert_trains_at(torch, _build(module), module, "reads-header")


def test_guard_rejects_a_hard_coded_width(tmp_path) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    module, _ = load_at(_guard_template(tmp_path, width="12"), WIDTHS["time_to_event_prediction"])
    with pytest.raises(RuntimeError, match="cannot be multiplied"):
        assert_trains_at(torch, _build(module), module, "hard-coded")


def test_guard_rejects_bins_and_a_non_tensor_output(tmp_path) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    widths = WIDTHS["time_to_event_prediction"]
    module, _ = load_at(_guard_template(tmp_path, out="10"), widths)
    with pytest.raises(AssertionError, match=r"output \(4, 10\); the Cox loss"):
        assert_trains_at(torch, _build(module), module, "bins")
    module, _ = load_at(_guard_template(tmp_path, ret="{'out': self.fc(x)}"), widths)
    with pytest.raises(AssertionError, match="returns dict, not a tensor"):
        assert_trains_at(torch, _build(module), module, "dict")


def test_guard_refuses_a_width_equal_to_the_default(tmp_path) -> None:
    with pytest.raises(AssertionError, match="is its default"):
        load_at(_guard_template(tmp_path), {"num_feature_points": 12})

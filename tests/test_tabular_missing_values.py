"""Every PyTorch template that reads table rows takes a missing value.

A run can turn the filling of missing values off, and then a NaN reaches the
model. It must count as zero: a NaN that passes through makes the loss, and with
it every weight, NaN. A table without missing values must be read unchanged.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"
CATEGORIES = ("tabular_classification", "tabular_regression", "time_to_event_prediction")
TEMPLATES = [p for c in CATEGORIES for p in sorted((ZOO / c / "pytorch").glob("*.py"))]


def _build(torch, path: pathlib.Path):
    """The template's model in eval mode, and a table of finite rows for it."""
    name = re.sub(r"\W", "_", f"missing_{path.relative_to(ZOO)}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(0)
    entry = getattr(module, "main_class", None) or module.main_method
    return getattr(module, entry)().eval(), torch.randn(4, module.num_feature_points)


def test_every_category_has_templates() -> None:
    """An empty scan would parametrize nothing and pass."""
    assert {p.parts[-3] for p in TEMPLATES} == set(CATEGORIES)


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.relative_to(ZOO).as_posix())
def test_a_missing_value_counts_as_zero(path: pathlib.Path) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    model, x = _build(torch, path)
    zero, missing = x.clone(), x.clone()
    zero[0, 0] = 0.0
    missing[0, 0] = float("nan")
    out = model(missing)
    assert torch.equal(out, model(zero)), "a missing value is not read as zero"
    out.square().sum().backward()
    bad = [n for n, p in model.named_parameters() if p.grad is not None and not p.grad.isfinite().all()]
    assert not bad, f"non-finite gradients in {bad[:5]}"


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.relative_to(ZOO).as_posix())
def test_a_complete_table_is_read_unchanged(path: pathlib.Path, monkeypatch) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    model, x = _build(torch, path)
    out = model(x)
    monkeypatch.setattr(torch, "nan_to_num", lambda value, *args, **kwargs: value)
    assert torch.equal(out, model(x)), "filling missing values changes a table that has none"

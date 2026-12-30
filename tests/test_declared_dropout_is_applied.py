"""A template that declares a dropout rate drops units while it trains.

A config class can accept an option it does not have and ignore it, so a template
can declare ``dropout=0.2`` and train with none. Two train-mode passes over the
same input must differ, and two eval-mode passes must not.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"

#: The categories whose templates take one float tensor their header describes.
CATEGORIES = (
    "tabular_classification",
    "tabular_regression",
    "time_series_classification",
    "time_series_forecasting",
    "time_to_event_prediction",
)
#: A rate above zero, as an argument, a default or a layer: ``dropout=0.2``, ``Dropout(0.2)``.
RATE = re.compile(r"dropout\w*\s*(?::\s*float\s*)?[=(]\s*(?:p\s*=\s*)?0?\.\d*[1-9]", re.IGNORECASE)


def _templates() -> list[pathlib.Path]:
    return [
        path
        for category in CATEGORIES
        for path in sorted((ZOO / category / "pytorch").glob("*.py"))
        if RATE.search(path.read_text(encoding="utf-8"))
    ]


def _build(path: pathlib.Path):
    name = re.sub(r"\W", "_", f"dropout_{path.relative_to(ZOO)}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    entry = getattr(module, "main_class", None) or module.main_method
    return module, getattr(module, entry)()


def test_templates_that_declare_a_rate_were_found() -> None:
    """The scan drives the parametrization below; an empty one would pass."""
    found = {path.stem for path in _templates()}
    assert {"patch_tst", "patch_tsmixer"} <= found


@pytest.mark.parametrize("path", _templates(), ids=lambda p: p.relative_to(ZOO).as_posix())
def test_a_declared_dropout_rate_is_applied(path: pathlib.Path) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    torch.manual_seed(0)
    module, model = _build(path)
    length = getattr(module, "sequence_length", None)
    shape = (4, length, module.num_feature_points) if length else (4, module.num_feature_points)
    x = torch.randn(shape)
    with torch.no_grad():
        model.train()
        assert not torch.equal(model(x), model(x)), "declares a dropout rate and applies none"
        model.eval()
        assert torch.equal(model(x), model(x)), "eval mode is not deterministic"

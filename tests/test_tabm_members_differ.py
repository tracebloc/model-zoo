"""TabM's ensemble members must be different functions of the input.

TabM is a BatchEnsemble: ``k`` weight-shared MLPs that differ only through
per-member multiplicative adapters, averaged at the head. The diversity comes
from initialising those adapters to RANDOM SIGNS. Initialised to ones, every
member is the same function, sees the same gradient, and stays identical for
the whole run -- the template then costs ``k`` forward passes and delivers one
MLP.

Two assertions, because either alone can be satisfied by a broken model: the
adapters differ across the member axis at init, and the members' hidden
activations differ for a real input, at init and after training steps.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"

TABM = (
    "tabular_classification/pytorch/tabm.py",
    "tabular_regression/pytorch/tabm.py",
)


def _load(rel: str):
    path = ZOO / rel
    spec = importlib.util.spec_from_file_location(re.sub(r"\W", "_", f"tabm_{rel}"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build(module):
    entry = getattr(module, "main_class", None) or module.main_method
    return getattr(module, entry)()


def test_both_templates_exist() -> None:
    for rel in TABM:
        assert (ZOO / rel).is_file(), rel


@pytest.mark.parametrize("rel", TABM)
def test_adapters_differ_across_members(rel: str) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    torch.manual_seed(0)
    model = _build(_load(rel))
    adapted = [(n, m) for n, m in model.named_modules() if hasattr(m, "r") and hasattr(m, "s")]
    assert adapted, f"{rel}: no layer has the adapters `r` and `s`, so nothing was checked"
    for name, layer in adapted:
        for which in ("r", "s"):
            adapter = getattr(layer, which)
            rows = {tuple(row) for row in adapter.detach().tolist()}
            assert len(rows) > 1, (
                f"{rel}: {name}.{which} is the same row for all {adapter.shape[0]} "
                "members, so every member is the same function"
            )


@pytest.mark.parametrize("steps", [0, 5])
@pytest.mark.parametrize("rel", TABM)
def test_members_compute_different_activations(rel: str, steps: int) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    torch.manual_seed(0)
    module = _load(rel)
    model = _build(module)
    x = torch.randn(4, module.num_feature_points)
    optimizer = torch.optim.Adam(model.parameters())
    for _ in range(steps):
        optimizer.zero_grad()
        ((model(x) - 1) ** 2).mean().backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        hidden = model.l1(x.unsqueeze(1).expand(4, model.k, -1))
    spread = (hidden - hidden[:, :1]).abs().max().item()
    assert spread > 1e-06, (
        f"{rel}: every one of the {model.k} members computes the same hidden "
        f"activation after {steps} steps (spread {spread:.3e}); the ensemble averages one model with itself"
    )

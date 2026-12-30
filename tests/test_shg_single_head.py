"""The stacked hourglass builds one output head, and it is the one it uses.

The stack returned the last head's output and discarded the other seven, which
were still built, still averaged every federated round, and could never train:
intermediate supervision is a training recipe, and nothing here supervises the
intermediate heads. One head per template, and every parameter in the file
reaches the loss.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"
TEMPLATES = ("shg.py", "shg_heatmap.py")


def _load(name: str):
    path = ZOO / "keypoint_detection" / "pytorch" / name
    spec = importlib.util.spec_from_file_location(f"shg_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(torch, module):
    torch.manual_seed(0)
    return getattr(module, module.main_class)()


@pytest.mark.parametrize("name", TEMPLATES)
def test_one_output_head_is_built(name: str) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    module = _load(name)
    model = _model(torch, module)

    heads = [key for key, _ in model.named_parameters() if key.startswith("output_layer")]
    stacks = len(model.hourglasses)
    assert stacks > 1, f"{name}: expected a stack of hourglasses, found {stacks}"
    assert heads and all(key.startswith("output_layer.") for key in heads), (
        f"{name}: {stacks} hourglasses carry these head parameters: {heads}; "
        "one head is used, so one head is built"
    )


@pytest.mark.parametrize("name", TEMPLATES)
def test_every_parameter_reaches_the_loss(name: str) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    module = _load(name)
    model = _model(torch, module)

    size = module.image_size
    out = model(torch.randn(2, 3, size, size))
    (out.float() ** 2).mean().backward()

    dead = [key for key, p in model.named_parameters() if p.grad is None or not p.grad.any()]
    assert not dead, f"{name}: parameters that receive no gradient: {dead}"

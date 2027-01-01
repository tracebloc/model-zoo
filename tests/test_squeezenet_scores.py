"""SqueezeNet's class scores are logits: they can go below 0, and every class can learn.

torchvision's ``squeezenet1_0`` ends its classifier in a ReLU. A class whose score
training pushes below 0 for every image then sits at 0 with no gradient and is never
learned, which with two classes happened on most random starts. The template drops
that ReLU; it holds no parameters, so a torchvision state dict still loads.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "model_zoo" / "image_classification" / "pytorch" / "squeezenet.py"
#: Starts on which the shipped ReLU left a class dead after 150 steps.
SEEDS = (0, 1, 5)


def _load():
    spec = importlib.util.spec_from_file_location("squeezenet_scores", TEMPLATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_class_score_can_be_negative() -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    module = _load()
    model = module.MyModel().eval()
    conv = model.model.classifier[1]
    with torch.no_grad():
        conv.weight.zero_()
        conv.bias.fill_(-1.0)
        out = model(torch.rand(1, 3, 64, 64))
    assert torch.allclose(out, torch.full_like(out, -1.0)), (
        f"scores {out.tolist()} with every logit set to -1: the head clamps them"
    )


def test_a_torchvision_state_dict_still_loads() -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    torchvision = pytest.importorskip("torchvision")
    module = _load()
    reference = torchvision.models.squeezenet1_0(num_classes=module.output_classes)
    module.MyModel().model.load_state_dict(reference.state_dict(), strict=True)


@pytest.mark.parametrize("seed", SEEDS)
def test_both_classes_of_two_images_are_learned(seed: int) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    module = _load()
    torch.manual_seed(seed)
    # eval() switches dropout off; SqueezeNet has no batch norm to freeze.
    model = module.MyModel().eval()
    x = torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(1000))
    y = torch.tensor([0, 1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    for _ in range(150):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        out = model(x)
    dead = [c for c in range(2) if bool((out[:, c] == 0).all())]
    assert not dead and loss.item() < 0.05, (
        f"seed {seed}: loss {loss.item():.3f}, classes scored 0 for both images: {dead}"
    )

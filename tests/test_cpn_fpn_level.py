"""The CPN head reads the FPN's finest level, and the seed keys stay put.

The pyramid is built over four backbone stages, and whichever level the head
reads is the only one that trains: the levels it does not read get no gradient
and are averaged each round as noise. The finest level is the one a keypoint
head wants, and it is also the level that keeps every lateral connection alive.

The seed carries the backbone, so the second guard pins the non-head keys and
shapes against a plain ``resnet50`` and ``FeaturePyramidNetwork``: a rename in
the module tree would leave a published template unable to load its seed.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"
TEMPLATES = ("cpn.py", "cpn_heatmap.py")


def _load(name: str):
    path = ZOO / "keypoint_detection" / "pytorch" / name
    spec = importlib.util.spec_from_file_location(f"cpn_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model(torch, module):
    torch.manual_seed(0)
    return getattr(module, module.main_class)()


@pytest.mark.parametrize("name", TEMPLATES)
def test_the_head_reads_the_finest_pyramid_level(name: str) -> None:
    """Level ``c1`` is stride 4, so the head sees a quarter-size map."""
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    module = _load(name)
    model = _model(torch, module)

    seen = []
    model.keypoint_head.register_forward_pre_hook(lambda _m, args: seen.append(args[0].shape))

    size = module.image_size
    model(torch.randn(2, 3, size, size))

    assert seen, "the keypoint head did not run"
    assert tuple(seen[0][-2:]) == (size // 4, size // 4), (
        f"{name}: the head read a {tuple(seen[0][-2:])} map, so it is not on the finest "
        f"level; stride 4 of a {size}px input is {size // 4}px"
    )


@pytest.mark.parametrize("name", TEMPLATES)
def test_every_lateral_connection_trains(name: str) -> None:
    """Each level's lateral conv must reach the loss, the finest one included."""
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    module = _load(name)
    model = _model(torch, module)

    size = module.image_size
    out = model(torch.randn(2, 3, size, size))
    (out.float() ** 2).mean().backward()

    dead = [
        name_
        for name_, p in model.fpn.inner_blocks.named_parameters()
        if p.grad is None or not p.grad.any()
    ]
    assert not dead, f"{name}: fpn.inner_blocks parameters with no gradient: {dead}"


@pytest.mark.parametrize("name", TEMPLATES)
def test_the_seed_keys_are_a_resnet50_and_a_pyramid(name: str) -> None:
    """Everything the hosted seed carries, named and shaped as torchvision names it."""
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    torchvision = pytest.importorskip("torchvision")
    from torchvision.ops import FeaturePyramidNetwork

    module = _load(name)
    model = _model(torch, module)

    reference = {}
    backbone = torchvision.models.resnet50(weights=None)
    carried = ("conv1.", "bn1.", "layer1.", "layer2.", "layer3.", "layer4.")
    for key, value in backbone.state_dict().items():
        if key.startswith(carried):
            reference[key] = tuple(value.shape)
    for key, value in FeaturePyramidNetwork([256, 512, 1024, 2048], 256).state_dict().items():
        reference[f"fpn.{key}"] = tuple(value.shape)

    excluded = tuple(module.SEED_EXCLUDED_PREFIXES)
    seeded = {
        key: tuple(value.shape)
        for key, value in model.state_dict().items()
        if not key.startswith(excluded) and not key.startswith("keypoint_head.")
    }
    assert seeded == reference, (
        f"{name}: the seed-carried keys no longer match a resnet50 and a pyramid, so a "
        "published seed would not strict-load"
    )

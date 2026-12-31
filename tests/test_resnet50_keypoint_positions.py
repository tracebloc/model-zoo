"""The resnet_50 keypoint template learns where a keypoint is.

A position read off the index of the highest heatmap cell has no gradient, and the
visibility value alone gives every parameter one, so a loss on x and y by itself is
what shows whether training can move a keypoint. Targets are pixels of the input image.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")

PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "model_zoo" / "keypoint_detection" / "pytorch" / "resnet_50.py"
)


@pytest.fixture(scope="module")
def template():
    spec = importlib.util.spec_from_file_location("resnet50_keypoint", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def model(template):
    torch.manual_seed(0)
    return template.SimpleBaseline(num_feature_points=4)


def test_a_loss_on_the_position_alone_reaches_every_parameter(template, model) -> None:
    size = template.image_size
    out = model(torch.randn(2, 3, size, size))
    out[..., :2].sum().backward()
    # A shift of the whole heatmap moves no weighted mean, so the last bias gets no gradient.
    dead = [
        name
        for name, p in model.named_parameters()
        if name != "final_layer.bias" and (p.grad is None or not p.grad.any())
    ]
    assert not dead, f"no position gradient: {dead}"


@pytest.mark.parametrize(("height", "width"), [(64, 64), (96, 128)])
def test_a_peak_is_read_in_pixels_of_the_input(model, height: int, width: int) -> None:
    """Each joint's heatmap is one sharp peak in a corner cell. The corners of the
    heatmap are the corners of the image, whatever the input size."""
    h, w = height // 4, width // 4
    corners = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)]
    heatmap = torch.zeros(1, 4, h, w)
    for joint, (row, col) in enumerate(corners):
        heatmap[0, joint, row, col] = 50.0 + joint
    model.final_layer.register_forward_hook(lambda *_: heatmap)
    with torch.no_grad():
        out = model.eval()(torch.zeros(1, 3, height, width))
    right, bottom = width - 1, height - 1
    want = [[0, 0, 50], [right, 0, 51], [0, bottom, 52], [right, bottom, 53]]
    torch.testing.assert_close(out[0], torch.tensor(want, dtype=out.dtype))


def test_the_template_overfits_a_small_batch(template, model) -> None:
    size = template.image_size
    x = torch.randn(4, 3, size, size)
    target = torch.rand(4, 4, 2) * (size - 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    errors = []
    for _ in range(60):
        out = model(x)
        errors.append((out[..., :2] - target).norm(dim=-1).mean().item())
        loss = ((out[..., :2] - target) ** 2).mean() + ((out[..., 2] - 1) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert errors[-1] < errors[0] / 4, f"position error {errors[0]:.1f} -> {errors[-1]:.1f} px"

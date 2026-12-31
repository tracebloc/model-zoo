"""The rtmpose template returns keypoint positions in pixels of the input image.

That is the frame of the platform's keypoint targets. A position left between 0 and 1
cannot come near them, however long the template trains.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")

PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "model_zoo" / "keypoint_detection" / "pytorch" / "rtmpose.py"
)


@pytest.fixture(scope="module")
def template():
    spec = importlib.util.spec_from_file_location("rtmpose_positions", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def model(template):
    torch.manual_seed(0)
    return template.MyModel(num_feature_points=2)


@pytest.mark.parametrize(("height", "width"), [(256, 256), (128, 192)])
def test_the_end_bins_are_the_end_pixels(model, height: int, width: int) -> None:
    """Joint 0 puts all its weight on the first x bin and the last y bin, joint 1 the
    other way round: the bottom left and the top right pixel of the input."""
    with torch.no_grad():
        for head, bins in ((model.head_x, (0, -1)), (model.head_y, (-1, 0))):
            head.weight.zero_()
            bias = head.bias.zero_().view(2, model.bins)
            for joint, position in enumerate(bins):
                bias[joint, position] = 100.0
        out = model.eval()(torch.rand(1, 3, height, width))
    want = torch.tensor([[0.0, height - 1, 1], [width - 1, 0, 1]])
    torch.testing.assert_close(out[0], want)


def test_the_template_overfits_a_small_batch(template, model) -> None:
    size = template.image_size
    x = torch.randn(3, 3, size, size)
    target = torch.rand(3, 2, 2) * (size - 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

    errors = []
    for _ in range(100):
        out = model(x)
        errors.append((out[..., :2] - target).norm(dim=-1).mean().item())
        loss = ((out[..., :2] - target) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert errors[-1] < errors[0] / 4, f"position error {errors[0]:.1f} -> {errors[-1]:.1f} px"

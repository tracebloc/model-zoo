"""The alphapose template's head, held to values worked out by hand, and built on
every backbone its ``NUM_LAYERS`` accepts."""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")

PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "model_zoo" / "keypoint_detection" / "pytorch" / "alphapose.py"
)


@pytest.fixture(scope="module")
def template():
    spec = importlib.util.spec_from_file_location("alphapose_head", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build(template, layers: int, joints: int = 5):
    return template.MyModel(joints, cfg={**template.config, "NUM_LAYERS": layers})


@pytest.mark.parametrize(("layers", "channels"), [(18, 512), (34, 512), (50, 2048), (101, 2048)])
def test_every_backbone_depth_predicts(template, layers: int, channels: int) -> None:
    model = _build(template, layers).eval()
    assert model.deconv_layers[0].in_channels == channels
    x = torch.rand(2, 3, template.image_size, template.image_size)
    with torch.no_grad():
        # Stride 32 for every depth, then three deconvolutions of stride 2.
        assert model.preact(x).shape == (2, channels, 2, 2)
        assert model.deconv_layers(model.preact(x)).shape == (2, 64, 16, 16)
        assert model(x).shape == (2, 5, 3)


def test_an_unknown_depth_is_refused(template) -> None:
    with pytest.raises(ValueError, match="Unsupported NUM_LAYERS: 20"):
        _build(template, 20)


def test_each_joint_reads_its_own_three_outputs(template) -> None:
    """The final map of joint ``j`` is ``j + 1`` everywhere, so its average is ``j + 1``.
    The linear layer copies that average, times 1, 10 and 100, into the joint's three
    outputs: joint 2 must read 3, 30 and 300."""
    model = _build(template, 18, joints=4).eval()
    with torch.no_grad():
        model.final_layer.weight.zero_()
        model.final_layer.bias.copy_(torch.arange(1.0, 5.0))
        model.fc.bias.zero_()
        model.fc.weight.zero_()
        for joint in range(4):
            for k, factor in enumerate((1.0, 10.0, 100.0)):
                model.fc.weight[3 * joint + k, joint] = factor
        out = model(torch.rand(2, 3, 64, 64))
    want = torch.tensor([[1.0, 10, 100], [2, 20, 200], [3, 30, 300], [4, 40, 400]])
    torch.testing.assert_close(out, want.expand(2, 4, 3))


@pytest.mark.parametrize("stride", [1, 2])
def test_a_shallow_block_adds_its_input_back(template, stride: int) -> None:
    """With its last norm at zero a block's own path is 0, so it returns its input,
    through its shortcut when it changes the size, cut at zero by the last ReLU."""
    block = _build(template, 18).preact.layer2[0 if stride == 2 else 1].eval()
    x = torch.randn(1, block.conv1.in_channels, 8, 8)
    with torch.no_grad():
        block.bn2.weight.zero_()
        shortcut = block.downsample(x) if stride == 2 else x
        torch.testing.assert_close(block(x.clone()), shortcut.clamp(min=0))
    assert shortcut.shape == (1, 128, 8 // stride, 8 // stride)

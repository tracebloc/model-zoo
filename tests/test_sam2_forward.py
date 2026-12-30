"""``semantic_segmentation/pytorch/sam2.py`` runs its forward pass.

The head reads ``last_hidden_state`` from the Hiera backbone, so its input
width must be that tensor's channel count, read from the backbone and never
written into the template. A dummy batch at the declared ``image_size`` must
come out as per-pixel logits for ``output_classes``, and a backbone of another
width must still build a head that fits it.
"""

import copy
import importlib.util
import pathlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

TEMPLATE = (
    pathlib.Path(__file__).resolve().parents[1]
    / "model_zoo" / "semantic_segmentation" / "pytorch" / "sam2.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("sam2_forward", TEMPLATE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sam2():
    return _load()


def _forward(module, batch):
    torch.manual_seed(0)
    model = module.MyModel().eval()
    x = torch.rand(batch, 3, module.image_size, module.image_size)
    with torch.no_grad():
        feats = model.backbone(x).last_hidden_state
        out = model(x)
    return model, feats, out


def test_sam2_forward_on_dummy_batch(sam2):
    model, feats, out = _forward(sam2, sam2.max_batch_size)
    size = sam2.image_size
    assert out.shape == (sam2.max_batch_size, sam2.output_classes, size, size)
    assert torch.isfinite(out).all()
    # last_hidden_state is channels-last; the head takes its last dimension.
    assert model.head.in_channels == feats.shape[-1]


def test_sam2_head_width_follows_the_backbone(sam2, monkeypatch):
    """Halve every stage width: a head written for one width would refuse it."""
    config = copy.deepcopy(sam2.CONFIG)
    backbone = config["backbone_config"]
    backbone["hidden_size"] //= 2
    backbone["embed_dim_per_stage"] = [w // 2 for w in backbone["embed_dim_per_stage"]]
    config["backbone_channel_list"] = [w // 2 for w in config["backbone_channel_list"]]
    monkeypatch.setattr(sam2, "CONFIG", config)

    model, feats, out = _forward(sam2, 1)
    assert feats.shape[-1] == config["backbone_channel_list"][0] != sam2_width(), (
        "the mutation did not change the backbone's width"
    )
    assert model.head.in_channels == feats.shape[-1]
    assert out.shape == (1, sam2.output_classes, sam2.image_size, sam2.image_size)


def sam2_width():
    """The committed template's backbone width, from a fresh load."""
    return _load().CONFIG["backbone_channel_list"][0]

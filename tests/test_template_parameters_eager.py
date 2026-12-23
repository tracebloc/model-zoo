"""Every PyTorch template builds all of its parameters in ``__init__``.

The averaging service builds a template with its entry point and no forward
pass, then places each edge's tensors by ``state_dict()`` key. A layer made on
the first forward pass, or an ``nn.Lazy*`` layer, exists on the edge and not
there, so the averaging step refuses the edge's weights and training stops.
``test_template_state_dict_stable.py`` scans the source for that shape; this
file runs every template, so a layer the scan cannot see is caught too.

WHAT IS ASSERTED
----------------
* the templates are DERIVED from ``model_zoo/index.v1.json``, never listed:
  every ``framework == "pytorch"`` row, and zero rows is a failure;
* each template builds with its entry point, and its ``state_dict()`` keys,
  shapes and dtypes are recorded; an uninitialised lazy tensor records as such;
* one eval-mode forward pass runs on the input its own header declares
  (``image_size``, ``input_channels``, ``sequence_length``,
  ``num_feature_points``), shaped the way its category and the index's
  ``model_type`` say the engine feeds it;
* the ``state_dict()`` after that pass is identical to the one before, and no
  tensor in it is uninitialised, even one the pass never reached.

``test_guard_*`` below break the check on purpose and show it going red.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"
INDEX = ZOO / "index.v1.json"

IMAGE_CATEGORIES = {
    "image_classification",
    "keypoint_detection",
    "object_detection",
    "semantic_segmentation",
}
#: Detectors that take a list of CHW images, as torchvision's do; others take a batch tensor.
LIST_INPUT_MODEL_TYPES = {"torchvision_detection", "rcnn"}
#: Token ids are drawn below this: inside every template's vocabulary (ESM-2's is 33).
TOKEN_ID_CEILING = 30

#: Templates whose forward pass fails for a reason of their own, so the check cannot run.
#: Strict: once one is fixed its entry goes red and must be removed.
FORWARD_BROKEN = {
    # TODO(tracebloc/model-zoo#709): the head expects 256 channels, the backbone gives 768.
    "semantic_segmentation/pytorch/sam2": RuntimeError,
}


def _pytorch_rows() -> list[dict]:
    rows = json.loads(INDEX.read_text(encoding="utf-8"))["templates"]
    return [row for row in rows if row.get("framework") == "pytorch"]


def _params() -> list:
    params = []
    for row in _pytorch_rows():
        marks = []
        broken = FORWARD_BROKEN.get(row["id"])
        if broken is not None:
            marks.append(pytest.mark.xfail(raises=broken, strict=True, reason="FORWARD_BROKEN"))
        params.append(pytest.param(row, id=row["id"], marks=marks))
    return params


def _load(path: pathlib.Path):
    """Exec a template, with its folder on ``sys.path`` for a sibling ``loss.py``."""
    name = re.sub(r"\W", "_", f"eager_{path.relative_to(ZOO)}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def _build(module):
    entry = getattr(module, "main_class", None) or module.main_method
    return getattr(module, entry)()


def _inputs(torch, module, model_type: str) -> tuple[tuple, dict]:
    """``(args, kwargs)`` for one forward pass, from the template's own header."""
    category = module.category
    if category in IMAGE_CATEGORIES:
        size = module.image_size
        x = torch.rand(1, getattr(module, "input_channels", 3), size, size)
        if model_type in LIST_INPUT_MODEL_TYPES:
            return (list(x),), {}
        return (x,), {}
    if hasattr(module, "tokenizer_file"):
        ids = torch.randint(1, TOKEN_ID_CEILING, (2, module.sequence_length))
        kwargs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        if category == "seq2seq":
            kwargs["decoder_input_ids"] = ids
        return (), kwargs
    if hasattr(module, "sequence_length"):
        return (torch.randn(2, module.sequence_length, module.num_feature_points),), {}
    return (torch.randn(2, module.num_feature_points),), {}


def _layout(torch, model) -> dict:
    """``{key: (shape, dtype)}`` of ``state_dict()``; a lazy tensor has no shape yet."""
    lazy = (torch.nn.parameter.UninitializedParameter, torch.nn.parameter.UninitializedBuffer)
    return {
        key: "uninitialized" if isinstance(value, lazy) else (tuple(value.shape), value.dtype)
        for key, value in model.state_dict(keep_vars=True).items()
    }


def assert_eager(torch, model, args: tuple, kwargs: dict, name: str) -> None:
    """One forward pass must leave ``state_dict()`` exactly as construction left it."""
    model.eval()
    before = _layout(torch, model)
    lazy = sorted(k for k, v in before.items() if v == "uninitialized")
    assert not lazy, (
        f"{name}: uninitialised lazy tensors after construction: {lazy[:5]}. Build every "
        "layer in __init__ with its size: the averaging service runs no forward pass."
    )
    with torch.no_grad():
        model(*args, **kwargs)
    after = _layout(torch, model)
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    changed = sorted(k for k in set(before) & set(after) if before[k] != after[k])
    assert not (added or removed or changed), (
        f"{name}: a forward pass changed state_dict(): added {added[:5]}, removed "
        f"{removed[:5]}, reshaped {changed[:5]}. Build every layer in __init__: the "
        "averaging service builds the model without a forward pass and refuses keys it lacks."
    )


def test_index_has_pytorch_templates() -> None:
    """A derivation that finds nothing is not a pass."""
    assert _pytorch_rows(), f"{INDEX}: no framework == 'pytorch' rows"


def test_forward_broken_names_indexed_templates() -> None:
    ids = {row["id"] for row in _pytorch_rows()}
    stale = sorted(set(FORWARD_BROKEN) - ids)
    assert not stale, f"FORWARD_BROKEN names templates the index does not have: {stale}"


@pytest.mark.parametrize("row", _params())
def test_template_builds_every_parameter_in_init(row: dict) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    selected = os.environ.get("MODEL_ZOO_FRAMEWORKS")
    if selected is not None and "pytorch" not in {s.strip() for s in selected.split(",")}:
        pytest.skip("MODEL_ZOO_FRAMEWORKS leaves pytorch templates to another job")
    path = ZOO / f"{row['id']}.py"
    assert path.is_file(), f"{row['id']}: the index names {path}, which does not exist"
    torch.manual_seed(0)
    module = _load(path)
    model = _build(module)
    args, kwargs = _inputs(torch, module, row.get("model_type") or "")
    assert_eager(torch, model, args, kwargs, row["id"])


def _guard_case(torch):
    nn = torch.nn

    class BuildsInForward(nn.Module):
        """The shape ``dsnt.py`` had: a head created on the first forward pass."""

        def __init__(self):
            super().__init__()
            self.body = nn.Linear(4, 8)
            self.head = None

        def forward(self, x):
            x = self.body(x)
            if self.head is None:
                self.head = nn.Linear(x.shape[1], 2)
            return self.head(x)

    class Lazy(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.LazyLinear(2)

        def forward(self, x):
            return self.head(x)

    class LazyNeverRun(Lazy):
        """A lazy layer the guard's forward pass does not reach."""

        def forward(self, x):
            return x

    return BuildsInForward, Lazy, LazyNeverRun


def test_guard_passes_an_eager_model() -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 2))
    assert_eager(torch, model, (torch.randn(2, 4),), {}, "eager")


def test_guard_rejects_a_layer_built_in_forward() -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    builds_in_forward, _, _ = _guard_case(torch)
    model = builds_in_forward()
    assert "head.weight" not in model.state_dict()
    with pytest.raises(AssertionError, match=r"added \['head\.bias', 'head\.weight'\]"):
        assert_eager(torch, model, (torch.randn(2, 4),), {}, "builds-in-forward")


def test_guard_rejects_a_lazy_layer() -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    _, lazy, never_run = _guard_case(torch)
    for model in (lazy(), never_run()):
        with pytest.raises(AssertionError, match=r"uninitialised lazy tensors .*\['head\.bias', 'head\.weight'\]"):
            assert_eager(torch, model, (torch.randn(2, 4),), {}, "lazy")

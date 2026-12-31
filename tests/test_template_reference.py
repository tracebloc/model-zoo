"""A template computes what it computed when its reference was stored.

An edit can change a template's calculation and leave the names and shapes of its
weights alone. Weights that were hosted or trained before it still load, and give other
predictions. Each template here gets weights and one input from a fixed rule, and a few
numbers of its output must match ``tests/template_reference.json``.

A deliberate change is one command, and its diff shows which templates now answer
differently. Hosted and trained weights of those templates belong to the old
calculation::

    make reference                      # every template
    make reference ONLY=yolov8_s        # the ones whose name matches

The templates are those that name a hosted weight file, found by
``tools/check_dump_coverage.py``, and those of ``ALSO``. The model runs in float64: the
numbers then agree between machines far beyond ``TOLERANCE``, and no rounding error can
reorder two boxes of a detector. It is built at the reduced input size of
``test_template_learns``.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import zlib

import pytest
from test_template_any_width import _build
from test_template_learns import DETECTORS, _load, _rows, _shrunk, _tensor

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"
REFERENCE = ROOT / "tests" / "template_reference.json"
WRITE = os.environ.get("MODEL_ZOO_REFERENCE") == "write"

#: Of the largest stored number of an output. Six digits are stored, and between processors
#: the numbers move by 1e-13 at most.
TOLERANCE = 1e-5
#: Numbers kept of each output tensor, spread evenly over it.
KEPT = 6

#: Templates with no hosted weight file whose calculation has been changed unnoticed.
ALSO = {
    "causal_language_modeling/pytorch/nanogpt_style_scratch",
    "masked_language_modeling/pytorch/relative_position_mlm",
    "object_detection/pytorch/yolov8_s",
    "tabular_classification/pytorch/ft_transformer",
    "time_to_event_prediction/pytorch/simple_neural",
}
#: Templates that are leaving the zoo.
LEAVING = {
    "image_classification/pytorch/aimv2",
    "image_classification/pytorch/hiera",
    "keypoint_detection/pytorch/sapiens",
    "semantic_segmentation/pytorch/mask2former",
    "semantic_segmentation/pytorch/segformer",
}


def _wanted() -> list[dict]:
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        from check_dump_coverage import EXPECTS_SEED, classify
    finally:
        sys.path.remove(str(ROOT / "tools"))
    return [
        row
        for row in _rows()
        if row["id"] in ALSO
        or (classify(ZOO / f"{row['id']}.py")[0] == EXPECTS_SEED and row["id"] not in LEAVING)
    ]


TEMPLATES = _wanted()


def _noise(torch, name: str, shape):
    """Numbers in [-1, 1) that depend on ``name`` and the position alone. Integer
    arithmetic, so they are the same on every machine and in every torch version."""
    count = 1
    for side in shape:
        count *= side
    mask = 0xFFFFFFFF
    x = torch.arange(count, dtype=torch.int64).add_(zlib.crc32(name.encode()))
    for factor in (0x9E3779B1, 0x45D9F3B):
        x.mul_(factor).bitwise_and_(mask)
        x.bitwise_xor_(x >> 16)
    return x.double().div_(2**31).sub_(1).reshape(tuple(shape))


def _fill(torch, model) -> None:
    """Every weight from its name: a matrix with rows of unit length on average, a scale
    near 1 and a bias near 0, so a signal neither dies nor explodes."""
    with torch.no_grad():
        for name, weight in model.named_parameters():
            noise = _noise(torch, name, weight.shape)
            if weight.ndim > 1:
                noise.mul_((3 / weight[0].numel()) ** 0.5)
            else:
                noise.mul_(0.1).add_(0.0 if name.endswith("bias") else 1.0)
            weight.copy_(noise)


def _output(torch, module, model) -> dict:
    """``{name: tensor}`` of the answer to one fixed input of two rows."""
    if hasattr(module, "tokenizer_file"):
        vocabulary = max(e.num_embeddings for e in model.modules() if isinstance(e, torch.nn.Embedding))
        noise = _noise(torch, "input", (2, module.sequence_length))
        ids = 5 + ((noise + 1) / 2 * (min(1000, vocabulary) - 5)).long()
        mask = torch.ones_like(ids)
        mask[1, -module.sequence_length // 4 :] = 0
        more = {"decoder_input_ids": ids.flip(1)} if module.category == "seq2seq" else {}
        return {"output": _tensor(model(input_ids=ids, attention_mask=mask, **more))}
    if hasattr(module, "image_size"):
        side = module.image_size
        x = _noise(torch, "input", (2, getattr(module, "input_channels", 3), side, side))
    else:
        series = [module.sequence_length] if hasattr(module, "sequence_length") else []
        x = _noise(torch, "input", (2, *series, module.num_feature_points))
    if getattr(module, "model_type", "") not in DETECTORS:
        return {"output": _tensor(model(x))}
    for part in model.modules():  # no trained weights, so no box would pass a threshold
        if hasattr(part, "score_thresh"):
            part.score_thresh = 0.0
    resize = getattr(model, "transform", None)
    if getattr(resize, "min_size", None) and not getattr(resize, "fixed_size", None):
        resize.min_size, resize.max_size = (side,), side
    found = model(list((x + 1) / 2))
    assert all(len(f["boxes"]) for f in found), "a detector that keeps every score found no box"
    fields = [f for f in ("boxes", "scores", "keypoints") if f in found[0]]
    return {field: torch.cat([f[field].flatten() for f in found]) for field in fields}


def _numbers(torch, row: dict, path: pathlib.Path | None = None) -> dict:
    """``{name: [KEPT numbers]}``, to six significant digits. ``path`` is a changed copy."""
    module = _load(path or ZOO / f"{row['id']}.py", _shrunk(row), row["id"])
    torch.manual_seed(0)
    model = _build(module).double().eval()
    _fill(torch, model)
    with torch.no_grad():
        output = _output(torch, module, model)
    kept = {}
    for name, tensor in output.items():
        flat = tensor.flatten()
        assert flat.isfinite().all(), f"{name} is not finite"
        spread = torch.linspace(0, len(flat) - 1, min(KEPT, len(flat))).long()
        kept[name] = [float(f"{value:.6g}") for value in flat[spread].tolist()]
    return kept


def _read() -> dict:
    return json.loads(REFERENCE.read_text(encoding="utf-8")) if REFERENCE.exists() else {}


def _write(stored: dict) -> None:
    """One line per template, sorted."""
    lines = [f"  {json.dumps(key)}: {json.dumps(stored[key])}" for key in sorted(stored)]
    REFERENCE.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


def _difference(got: dict, stored: dict) -> str | None:
    """What moved by more than ``TOLERANCE``, or None."""
    if {k: len(v) for k, v in got.items()} != {k: len(v) for k, v in stored.items()}:
        return f"has other outputs: {got}, stored {stored}"
    for name, want in stored.items():
        scale = max(map(abs, want)) or 1.0
        off = max(abs(a - b) for a, b in zip(got[name], want)) / scale
        if not off <= TOLERANCE:
            return f"{name} moved by {off:.1e} of its largest number: {got[name]}, stored {want}"
    return None


def test_every_template_has_one_reference() -> None:
    wanted = {row["id"] for row in TEMPLATES}
    assert ALSO < wanted
    if WRITE:  # a template that left the list leaves the file
        _write({key: value for key, value in _read().items() if key in wanted})
        return
    assert set(_read()) == wanted, "run `make reference` and commit tests/template_reference.json"


@pytest.mark.parametrize("row", TEMPLATES, ids=lambda row: row["id"])
def test_a_template_still_computes_its_reference(row: dict) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    got = _numbers(torch, row)
    stored = _read()
    if WRITE:
        _write({**stored, row["id"]: got})
        return
    assert row["id"] in stored, "run `make reference` and commit tests/template_reference.json"
    moved = _difference(got, stored[row["id"]])
    assert moved is None, (
        f"{row['id']} {moved}\nWeights hosted or trained before this change now give other "
        f"predictions. If that is meant: make reference ONLY={row['id'].rsplit('/', 1)[-1]}"
    )


@pytest.mark.skipif(WRITE, reason="writes the references")
def test_guard_a_changed_calculation_is_noticed(tmp_path) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    row = next(r for r in TEMPLATES if r["id"] == "time_to_event_prediction/pytorch/simple_neural")
    source, line = (ZOO / f"{row['id']}.py").read_text(encoding="utf-8"), "x = self.relu1(x)\n"
    assert source.count(line) == 1
    changed = tmp_path / "simple_neural.py"
    changed.write_text(source.replace(line, "\n"), encoding="utf-8")
    got, stored = _numbers(torch, row, changed), _read()[row["id"]]
    assert "output moved by" in (_difference(got, stored) or "")
    assert "has other outputs" in _difference({"output": got["output"][:1]}, stored)

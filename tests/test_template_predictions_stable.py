"""A template's prediction depends on its input and its weights, and nothing else.

For every PyTorch template, in eval mode:

* a row gives the same prediction alone (a batch of 1) as beside other rows. A
  model that lets one row reach another's output scores the same row differently
  on every shuffle: ``nn.RNN`` given a 2-D tabular batch reads the rows as timesteps;
* every output is finite, and has the shape its category's trainer reads;
* the weights hold the whole model: saved and loaded into a fresh build, they give
  back the same prediction, bit for bit. A buffer drawn at random and left out of
  the ``state_dict`` does not, and averaging would lose it without a word.

The tabular and time-series templates run wherever torch is installed. The rest take
minutes, so they run in the ``sdk-upload`` CI job. Locally::

    MODEL_ZOO_SDK_UPLOAD=1 pytest tests/test_template_predictions_stable.py

``KNOWN`` lists templates with an open bug here, each strict: a fixed one goes red
until its entry is removed. ``test_guard_*`` show each check going red.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"

#: A row's drift between batches, relative to the largest output. Float32 noise
#: reaches 2e-06 here; one row's value reaching another's output is far above.
TOLERANCE = 1e-05

#: Side a detector resizes its images to: a sixth of the work of its declared 800.
DETECTOR_SIDE = 320

TABLES = ("tabular_classification", "tabular_regression", "time_to_event_prediction")
SERIES = ("time_series_classification", "time_series_forecasting")
#: Too big for every torch job, though its category is light.
HEAVY = {"time_series_forecasting/pytorch/timesfm"}

KNOWN = {
    "keypoint_detection/pytorch/sapiens": (r"a row's output moves by", "#847"),
    "semantic_segmentation/pytorch/fcn": (r"output \(2, 2, 512, 512\)", "#848"),
}


def _id(path: pathlib.Path) -> str:
    return path.relative_to(ZOO).with_suffix("").as_posix()


def _templates() -> list[pathlib.Path]:
    declares = re.compile(r'^\s*framework\s*=\s*["\']pytorch["\']', re.M)
    return sorted(p for p in ZOO.rglob("*.py") if declares.search(p.read_text(encoding="utf-8")))


def _is_light(path: pathlib.Path) -> bool:
    return path.relative_to(ZOO).parts[0] in TABLES + SERIES and _id(path) not in HEAVY


def _params() -> list:
    params = []
    for path in _templates():
        marks = []
        if not _is_light(path):
            marks.append(
                pytest.mark.skipif(
                    os.environ.get("MODEL_ZOO_SDK_UPLOAD") != "1",
                    reason="runs in the sdk-upload CI job (MODEL_ZOO_SDK_UPLOAD=1)",
                )
            )
        if _id(path) in KNOWN:
            message, bug = KNOWN[_id(path)]
            error = pytest.RaisesExc(AssertionError, match=message)
            marks.append(pytest.mark.xfail(raises=error, strict=True, reason=f"KNOWN, {bug}"))
        params.append(pytest.param(path, id=_id(path), marks=marks))
    return params


def _load(path: pathlib.Path):
    name = re.sub(r"\W", "_", f"stable_{_id(path)}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))  # a folder template imports its siblings by name
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def _is_detector(module) -> bool:
    return getattr(module, "model_type", "") in ("torchvision_detection", "rcnn")


def _build(torch, module, seed: int):
    """The template's model in eval mode, with nothing that would hide a difference:

    * a weight that starts at zero is filled, or a zeroed head returns 0 for any row;
    * a detector keeps boxes of any score, or an untrained one returns none. It runs in
      float64, where rounding cannot reorder two boxes of nearly the same score.
    """
    torch.manual_seed(seed)
    model = getattr(module, getattr(module, "main_class", None) or module.main_method)()
    for parameter in model.parameters():
        if parameter.ndim > 1 and not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)
    if _is_detector(module):
        model.double()
        for part in model.modules():
            if hasattr(part, "score_thresh"):
                part.score_thresh = 0.0
            if hasattr(part, "detections_per_img"):
                part.detections_per_img = 10  # each one costs a keypoint head's pass
        resize = getattr(model, "transform", None)
        if getattr(resize, "min_size", None) and not getattr(resize, "fixed_size", None):
            resize.min_size, resize.max_size = (DETECTOR_SIDE,), DETECTOR_SIDE
    return model.eval()


def _batch(torch, module, model):
    """``(n, call)``: ``call(model, rows)`` feeds the picked rows as the trainer does."""
    torch.manual_seed(0)
    category = module.category
    if hasattr(module, "tokenizer_file") or category in ("embeddings", "seq2seq"):
        length = module.sequence_length
        pad = getattr(getattr(model, "config", None), "pad_token_id", None) or 0
        ids = torch.randint(5, 24, (2, length))  # ordinary tokens in the smallest vocabulary
        mask = torch.ones_like(ids)
        ids[1, length // 2 :], mask[1, length // 2 :] = pad, 0

        def call(m, rows):
            extra = {"decoder_input_ids": ids[rows]} if category == "seq2seq" else {}
            return m(input_ids=ids[rows], attention_mask=mask[rows], **extra)

        return 2, call
    if hasattr(module, "image_size"):
        n = 2
        x = torch.rand(n, getattr(module, "input_channels", 3), module.image_size, module.image_size)
        if _is_detector(module):
            return n, lambda m, rows: m(list(x[rows].double()))
    else:
        n = 6
        length = getattr(module, "sequence_length", None)
        x = torch.randn(n, *([length] if length else []), module.num_feature_points)
    return n, lambda m, rows: m(x[rows])


#: What a trainer reads of a model output object, in its order of preference.
OUTPUT_FIELDS = ("logits", "last_hidden_state")


def _per_row(output, n: int) -> list[dict]:
    """The output as one ``{name: tensor}`` per row, whatever the category returns."""
    if isinstance(output, list):  # a detector: one dict per image
        assert len(output) == n, f"{len(output)} predictions for {n} images"
        return output
    if not hasattr(output, "shape"):
        name = next((f for f in OUTPUT_FIELDS if getattr(output, f, None) is not None), None)
        assert name, f"output {type(output).__name__} carries none of {OUTPUT_FIELDS}"
        output = getattr(output, name)
    assert len(output) == n, f"output {tuple(output.shape)} for a batch of {n}"
    return [{"output": output[i]} for i in range(n)]


def _assert_shape(torch, module, model, row: dict, n: int) -> None:
    """One row's output against what the category's trainer reads."""
    category = module.category
    classes = getattr(module, "output_classes", None)
    if _is_detector(module):
        count = len(row["boxes"])
        assert count, "a detector that keeps every score returned no box"
        assert row["boxes"].shape == (count, 4) and row["scores"].shape == (count,)
        assert row["labels"].shape == (count,)
        # 0 is the background channel, which only an untrained head ever picks.
        assert 0 <= row["labels"].min() and row["labels"].max() <= classes, "a label out of range"
        if category == "keypoint_detection":
            assert row["keypoints"].shape == (count, module.num_feature_points, 3)
        return
    got = tuple(row["output"].shape)
    if category == "object_detection":  # a grid of cells: the classes, then two boxes of 5
        ok = len(got) == 3 and got[0] == got[1] and got[2] == classes + 2 * 5
    elif category == "keypoint_detection" and module.model_type == "heatmap":
        ok = len(got) == 3 and got[0] == module.num_feature_points
    elif category == "keypoint_detection":
        ok = got == (module.num_feature_points, 3)
    elif category == "semantic_segmentation":  # the mask is resized to a smaller output
        ok = len(got) == 3 and got[0] == classes and got[1] == got[2] <= module.image_size
    elif category == "token_classification":
        ok = got == (module.sequence_length, classes)
    elif category in ("masked_language_modeling", "causal_language_modeling", "seq2seq"):
        words = max(m.num_embeddings for m in model.modules() if isinstance(m, torch.nn.Embedding))
        ok = got == (module.sequence_length, words)
    elif category == "embeddings":
        ok = len(got) == 2 and got[0] == module.sequence_length
    elif category == "time_to_event_prediction":
        ok = got in {(), (1,)}
    elif category == "time_series_forecasting":
        # A univariate template forecasts its one channel.
        ok = got in {(module.forecast_horizon,), (module.forecast_horizon, 1)}
    elif category in ("tabular_regression", "text_regression"):
        ok = got == (1,)
    else:
        ok = got == (classes,)
    assert ok, f"output {(n, *got)} is not what a {category} trainer reads"


def _assert_same(torch, name: str, one: dict, other: dict, scale: dict, tolerance: float, why: str) -> None:
    assert one.keys() == other.keys(), f"{name}: outputs {sorted(one)} and {sorted(other)}; {why}"
    for key, value in one.items():
        assert value.shape == other[key].shape, (
            f"{name}: {key} is {tuple(value.shape)}, then {tuple(other[key].shape)}; {why}"
        )
        drift = (value.double() - other[key].double()).abs().max().item()
        assert drift <= tolerance * scale[key], (
            f"{name}: a row's output moves by {drift:.3e} ({key}, largest {scale[key]:.3e}); {why}"
        )


def _tells_apart(batched: list[dict]) -> bool:
    """Whether the first and last row's outputs differ by more than ``TOLERANCE``:
    below that a leak between them would pass unseen."""
    first, last = batched[0], batched[-1]
    return any(
        first[k].shape != last[k].shape
        or (first[k].double() - last[k].double()).abs().max() > TOLERANCE * first[k].abs().max()
        for k in first
    )


def _fit_batch_norms(torch, model, call, n: int) -> None:
    """Give each batch norm the statistics of one batch, as training would. Without
    them the signal fades layer by layer: an untrained yolo_v1 answers any image alike."""
    norms = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for norm in norms:
        norm.momentum = 1.0
        norm.train()
    if norms:
        call(model, slice(0, n))
    model.eval()


def assert_stable(torch, module, name: str, weights: pathlib.Path) -> None:
    """Every check of this file on one template."""
    model = _build(torch, module, seed=0)
    n, call = _batch(torch, module, model)
    with torch.no_grad():
        batched = _per_row(call(model, slice(0, n)), n)
        if not _tells_apart(batched):
            _fit_batch_norms(torch, model, call, n)
            batched = _per_row(call(model, slice(0, n)), n)
        # Every row of a cheap template, the last of a slow one.
        alone = {i: _per_row(call(model, slice(i, i + 1)), 1)[0] for i in range(n) if n > 2 or i}

        for row in batched:
            _assert_shape(torch, module, model, row, n)
            for key, value in row.items():
                assert torch.isfinite(value).all(), f"{name}: {key} is not finite"
        assert _tells_apart(batched), (
            f"{name}: two different rows give one output, so this test would see nothing"
        )
        scale = {k: max(r[k].abs().max().item() for r in batched) for k in batched[0]}
        for i, row in alone.items():
            _assert_same(
                torch, name, batched[i], row, scale, TOLERANCE, "the batch is leaking across rows"
            )

        torch.save(model.state_dict(), weights)
        del model
        fresh = _build(torch, module, seed=1)
        fresh.load_state_dict(torch.load(weights, mmap=True))
        weights.unlink()
        reloaded = _per_row(call(fresh, slice(n - 1, n)), 1)[0]
    _assert_same(
        torch, name, alone[n - 1], reloaded, scale, 0.0, "its saved weights do not give it back"
    )


def test_templates_were_found() -> None:
    """Guard the guard: the scan drives the parametrization, so an empty one would
    pass this file on nothing at all."""
    found = _templates()
    categories = {p.name for p in ZOO.iterdir() if (p / "pytorch").is_dir()}
    assert {p.relative_to(ZOO).parts[0] for p in found} == categories
    assert sum(map(_is_light, found)) >= 12, [_id(p) for p in found]
    assert HEAVY | set(KNOWN) <= {_id(p) for p in found}


@pytest.mark.parametrize("path", _params())
def test_a_prediction_depends_on_its_row_and_weights_alone(path: pathlib.Path, tmp_path) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    assert_stable(torch, _load(path), _id(path), tmp_path / "weights.pt")


_TOY = '''
import torch
import torch.nn as nn

category = "tabular_classification"
main_class = "MyModel"
num_feature_points = 4
output_classes = 3


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(num_feature_points, output_classes)
        self.register_buffer("saved", torch.randn(num_feature_points))
        self.register_buffer("unsaved", torch.randn(num_feature_points), persistent=False)

    def forward(self, x):
        {body}
'''

#: A forward pass per defect, and the message it must be refused with.
DEFECTS = {
    "mixes rows": ("return self.fc(x - x.mean(dim=0, keepdim=True))", "leaking across rows"),
    "random in eval mode": ("return nn.functional.dropout(self.fc(x))", "leaking across rows"),
    "not finite": ("return self.fc(x).log() / 0", "is not finite"),
    "loses a batch of 1": ("return self.fc(x).squeeze()", "for a batch of 1"),
    "one class short": ("return self.fc(x)[:, 1:]", "is not what a tabular_classification"),
    "ignores its input": ("return self.fc(x * 0)", "two different rows give one output"),
    "unsaved state": ("return self.fc(x + self.unsaved)", "saved weights do not give it back"),
}


def _toy(tmp_path: pathlib.Path, body: str):
    # A real file outside model_zoo/: coverage looks up the source a module's __file__ names.
    path = tmp_path / "toy.py"
    path.write_text(_TOY.format(body=body), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("toy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, tmp_path / "weights.pt"


def test_guard_passes_a_sound_model(tmp_path) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    module, weights = _toy(tmp_path, "return self.fc(x + self.saved)")
    assert_stable(torch, module, "sound", weights)


@pytest.mark.parametrize("defect", DEFECTS)
def test_guard_rejects(defect: str, tmp_path) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    body, message = DEFECTS[defect]
    module, weights = _toy(tmp_path, body)
    with pytest.raises(AssertionError, match=message):
        assert_stable(torch, module, defect, weights)

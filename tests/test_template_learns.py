"""Every PyTorch template learns: it overfits one tiny batch.

A training step that runs, with a finite loss and some gradient, does not show that a
template can learn its target. A keypoint model that reads its positions off an argmax,
or returns them as a share of the image, passes all of that and never gets nearer.

Each template of ``model_zoo/index.v1.json`` trains on a batch of a few rows with
random targets, and its error must fall to ``SHARE`` of the lower of

* its error before training, and
* the error of the best answer that ignores the input: the same prediction for every
  row. Getting under it takes an output that depends on the input.

The error is the category's own loss, except where that loss says little about the
prediction: keypoints are held to the distance between the predicted and the true
position, segmentation to the share of wrong pixels, detectors to the overlap of their
best box with the object, and the YOLO folder templates to the box and class they predict
in the object's cell.

One learning rate does not fit every architecture, so a template gets a fresh start at
each of its ``RATES`` and learns if it learns at one. The seeds are fixed, dropout is off and
training stops at the bar. ``MODEL_ZOO_LEARN_SEED`` picks another seed, and each test
prints the steps it took (``-rP``)::

    MODEL_ZOO_LEARN=1/1 pytest tests/test_template_learns.py -rP

``MODEL_ZOO_LEARN=I/N`` runs part I of N, as the ``template-learns`` CI job does. Without
it only the small table and time-series templates run. A template above ``SIZE_LIMIT`` is
skipped by name. ``NOT_LEARNING`` lists the templates with an open bug, each a strict
expected failure.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import pathlib
import re
import sys
import types

import pytest
from test_template_any_width import FIXED_WIDTH, _build, _cox_loss

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"
INDEX = ZOO / "index.v1.json"

#: Below one half: a model that learns one of two rows, and nothing of the other, sits at 0.5.
SHARE = 0.4
FAILURE = "does not learn one tiny batch"
#: Parameters. Above it a training step does not fit a CI runner's time and memory.
SIZE_LIMIT = 300_000_000

LIGHT = (
    "tabular_classification",
    "tabular_regression",
    "time_series_classification",
    "time_series_forecasting",
    "time_to_event_prediction",
)
#: Per category, the rates to try in turn and the steps each one gets.
RATES = {
    "keypoint_detection": ((3e-3, 1e-3, 1e-4, 1e-2), 500),
    "masked_language_modeling": ((1e-4, 1e-3), 150),
    "object_detection": ((2e-4, 1e-3), 250),
    "semantic_segmentation": ((1e-3, 1e-4), 300),
    "sentence_pair_classification": ((1e-4, 1e-3), 150),
    "text_classification": ((1e-4, 1e-3), 150),
    "time_to_event_prediction": ((1e-2, 3e-2), 1000),
    "token_classification": ((1e-4, 1e-3), 150),
}
DEFAULT_RATES = ((1e-3, 1e-4, 3e-3), 150)
#: The same for one template.
OWN_RATES = {
    # An open bug: at 1e-4 it learns from about half of the random starts, here from none.
    "image_classification/pytorch/squeezenet": ((1e-3,), 150),
    # At 1e-3 and above the ReLU in front of its last layer dies.
    "keypoint_detection/pytorch/cpn_heatmap": ((1e-4,), 500),
    # An open bug: with the signal kept level from stack to stack it learns in under 30 steps.
    "keypoint_detection/pytorch/shg": ((1e-3,), 60),
    "keypoint_detection/pytorch/shg_heatmap": ((1e-4, 1e-3), 300),
    # An open bug, tracebloc/model-zoo#914: from some starts one side of the box never learns, and
    # which ones depends on the machine. So more rates, each with fewer steps.
    "object_detection/pytorch/fcos": ((1e-4, 5e-5, 2e-4, 1e-3), 150),
    "object_detection/pytorch/fcos_convnext_small": ((1e-4, 5e-5, 2e-4, 1e-3), 150),
    "object_detection/pytorch/fcos_swin_t": ((1e-4, 5e-5, 2e-4, 1e-3), 150),
    # No region proposals and no anchors, so it is slow by design: 200 steps with two stages.
    "object_detection/pytorch/sparse_rcnn": ((1e-4,), 400),
    # Its output sigmoid saturates at the detectors' rates.
    "object_detection/pytorch/yolo_v1/model": ((1e-5,), 150),
    # Slow steps, and an open bug: without the sigmoid it names it learns in 16 steps.
    "semantic_segmentation/pytorch/oneformer": ((1e-4,), 40),
}
#: Model types that return a dict of losses in training and boxes in evaluation.
DETECTORS = ("torchvision_detection", "rcnn")
#: Header fields rewritten to a smaller value, where the template declares a larger one.
SMALL = {
    "keypoint_detection": {"image_size": 32},
    "object_detection": {"image_size": 160},
    "semantic_segmentation": {"image_size": 64},
    "image_classification": {"image_size": 96},
    "time_series_forecasting": {"sequence_length": 32},
}
#: The same for one template. An empty entry keeps its own values.
OWN_SMALL = {
    # Its first linear layer is written for a grid of 7 by 7 cells.
    "object_detection/pytorch/yolo_v1/model": {},
    # One of its eight equal stacks: the others run at the full image size, 16 times the work.
    # It does not show what eight in a row do to the signal; shg keeps them all.
    "keypoint_detection/pytorch/shg_heatmap": {"image_size": 64, "    def __init__(self, num_stacks": 1},
    # Two of its six equal stages: the refinement of one stage by the next still trains.
    "object_detection/pytorch/sparse_rcnn": {"image_size": 160, "NUM_STAGES": 2},
}
#: A detector evaluates every this many steps: a decoded box needs a second forward pass.
DETECTOR_EVERY = 5

#: Templates that do not learn, each with its ticket. Strict: a fix has to take its line out.
NOT_LEARNING = {
    "image_classification/pytorch/squeezenet": "tracebloc/model-zoo#887",
    "keypoint_detection/pytorch/shg": "tracebloc/model-zoo#899",
    "semantic_segmentation/pytorch/oneformer": "tracebloc/model-zoo#891",
}


def _rows() -> list[dict]:
    rows = json.loads(INDEX.read_text(encoding="utf-8"))["templates"]
    return sorted((r for r in rows if r["framework"] == "pytorch"), key=lambda r: r["id"])


def _part(value: str | None) -> tuple[int, int] | None:
    """``MODEL_ZOO_LEARN``: part I of N, or None when it is unset."""
    if value is None:
        return None
    match = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", value)
    assert match and int(match[1]) <= int(match[2]), f"MODEL_ZOO_LEARN={value!r} is not I/N"
    return int(match[1]), int(match[2])


def _selected(rows: list[dict], part: tuple[int, int] | None) -> list[dict]:
    """The rows a run trains. A category's templates cost about the same, so dealing the
    sorted rows out in turn balances the parts."""
    if part is None:
        return [r for r in rows if r["category"] in LIGHT and r["params"] <= SIZE_LIMIT]
    return rows[part[0] - 1 :: part[1]]


def _params() -> list:
    params = []
    for row in _selected(_rows(), _part(os.environ.get("MODEL_ZOO_LEARN"))):
        marks = []
        if row["params"] > SIZE_LIMIT:
            size = f"{row['params'] / 1e6:.0f}M parameters, above the {SIZE_LIMIT / 1e6:.0f}M limit"
            marks.append(pytest.mark.skip(reason=f"{row['id']}: {size}"))
        if row["id"] in NOT_LEARNING:
            error = pytest.RaisesExc(AssertionError, match=FAILURE)
            marks.append(pytest.mark.xfail(raises=error, strict=True, reason=NOT_LEARNING[row["id"]]))
        params.append(pytest.param(row, id=row["id"], marks=marks))
    return params


def _shrunk(row: dict) -> dict:
    if row["id"] in OWN_SMALL:
        return OWN_SMALL[row["id"]]
    if row["id"] in FIXED_WIDTH:
        return {}
    small = SMALL.get(row["category"], {"sequence_length": 16})
    if "heatmap" in row["id"] or row["id"].endswith("/shg"):
        return {"image_size": 64}  # a peak needs more than a few cells, an hourglass five halvings
    return small


def _load(path: pathlib.Path, small: dict, name: str = "") -> types.ModuleType:
    """The template, with each field of ``small`` it declares larger rewritten."""
    source = path.read_text(encoding="utf-8")
    for field, value in small.items():
        declared = re.compile(rf"^{re.escape(field)}\s*=\s*(\d+)", re.MULTILINE)
        found = declared.findall(source)
        assert found or field not in OWN_SMALL.get(name, {}), f"{name} declares no {field!r}"
        if found and int(found[0]) > value:
            source = declared.sub(f"{field} = {value}", source)
    module = types.ModuleType(re.sub(r"\W", "_", f"learns_{path.parent.name}_{path.stem}"))
    module.__file__ = str(path)
    sys.path.insert(0, str(path.parent))  # a folder template imports its siblings by name
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    finally:
        sys.path.remove(str(path.parent))
    return module


def _quiet(torch, model) -> None:
    """Turn off what draws random numbers in training, and a detector's surplus regions."""
    for part in model.modules():
        if isinstance(part, torch.nn.modules.dropout._DropoutNd) or type(part).__name__ == "StochasticDepth":
            part.p = 0.0
        if isinstance(part, torch.nn.MultiheadAttention):
            part.dropout = 0.0
        if type(part).__name__ == "DropPath":
            part.drop_prob = 0.0
        if hasattr(part, "_post_nms_top_n"):
            part._post_nms_top_n = {"training": 64, "testing": 64}
        if hasattr(part, "fg_bg_sampler"):
            part.fg_bg_sampler.batch_size_per_image = min(64, part.fg_bg_sampler.batch_size_per_image)


class Problem:
    """One tiny batch: ``call(model)`` predicts it, ``loss(output)`` trains it,
    ``error(output)`` is what must fall and ``blind`` its value for the best answer that
    ignores the input. ``judge`` replaces ``error`` where a prediction needs eval mode."""

    def __init__(self, call, loss, blind, error=None, judge=None):
        self.call, self.loss, self.blind = call, loss, float(blind)
        self.error, self.judge = error or loss, judge


def _entropy(torch, labels) -> float:
    """The cross-entropy of answering every row with the labels' own frequencies."""
    share = torch.bincount(labels[labels >= 0]).float() / (labels >= 0).sum()
    return -(share[share > 0] * share[share > 0].log()).sum()


def _tensor(output):
    for field in ("logits", "last_hidden_state"):
        if getattr(output, field, None) is not None:
            return getattr(output, field)
    return output


def _text(torch, m, model) -> Problem:
    fn, rows, length = torch.nn.functional, 4, m.sequence_length
    vocabulary = max(e.num_embeddings for e in model.modules() if isinstance(e, torch.nn.Embedding))
    top = min(1000, vocabulary - 8)
    ids = torch.randint(5, top, (rows, length))
    more = {}

    def call(net):
        return _tensor(net(input_ids=ids, attention_mask=torch.ones_like(ids), **more))

    category = m.category
    if category == "embeddings":  # rows i and i + 2 are a pair, and share no word by design
        def loss(hidden):
            left, right = hidden.mean(1)[:2], hidden.mean(1)[2:]
            alike = fn.cosine_similarity(left[:, None], right[None], dim=-1) / 0.05
            return fn.cross_entropy(alike, torch.tensor([1, 0]))
        return Problem(call, loss, math.log(2))
    if category == "multi_label_text_classification":
        labels = (torch.arange(m.output_classes) + torch.arange(rows)[:, None]) % 2
        return Problem(
            call, lambda out: fn.binary_cross_entropy_with_logits(out, labels.float()), math.log(2)
        )
    if category == "text_regression":
        values = torch.linspace(-1, 1, rows)[:, None]
        return Problem(call, lambda out: fn.mse_loss(out, values), values.var(correction=0))
    if category in ("text_classification", "sentence_pair_classification"):
        labels = torch.arange(rows) % m.output_classes
        return Problem(call, lambda out: fn.cross_entropy(out, labels), _entropy(torch, labels))
    if category == "token_classification":
        labels = torch.randint(0, m.output_classes, (rows, length))
    elif category == "masked_language_modeling":
        labels = torch.full_like(ids, -100)
        labels[:, 1::4] = ids[:, 1::4]
        ids[:, 1::4] = 4
    elif category == "causal_language_modeling":
        labels = torch.cat([ids[:, 1:], torch.full((rows, 1), -100)], dim=1)
    else:
        assert category == "seq2seq", f"no learning problem for the category {category!r}"
        labels = torch.randint(5, top, (rows, length))
        more["decoder_input_ids"] = torch.cat([torch.zeros_like(ids[:, :1]), labels[:, :-1]], dim=1)
    return Problem(
        call,
        lambda out: fn.cross_entropy(out.flatten(0, 1), labels.flatten(), ignore_index=-100),
        _entropy(torch, labels),
    )


def _table(torch, m, model) -> Problem:
    fn, rows, category = torch.nn.functional, 10, m.category
    series = [m.sequence_length] if category.startswith("time_series") else []
    x = torch.randn(rows, *series, m.num_feature_points)

    def call(net):
        return net(x)

    if category == "time_to_event_prediction":
        duration, event = torch.randperm(rows) + 1.0, torch.ones(rows)

        def loss(risk):
            return _cox_loss(torch, risk.reshape(rows), event, duration)
        return Problem(call, loss, loss(torch.zeros(rows)))
    if category in ("time_series_forecasting", "tabular_regression"):
        y = torch.randn(rows, getattr(m, "forecast_horizon", 1))
        blind = y.var(dim=0, correction=0).mean()
        return Problem(call, lambda out: fn.mse_loss(out.reshape(y.shape), y), blind)
    labels = torch.arange(rows) % m.output_classes
    return Problem(call, lambda out: fn.cross_entropy(out, labels), _entropy(torch, labels))


def _image(torch, m, model) -> Problem:
    fn, rows, side = torch.nn.functional, 2, m.image_size
    channels = getattr(m, "input_channels", 3)
    x = fn.interpolate(torch.randn(rows, channels, 4, 4), size=(side, side))

    def call(net):
        return _tensor(net(x))

    if m.category == "image_classification":
        labels = torch.arange(rows)
        return Problem(call, lambda out: fn.cross_entropy(out, labels), _entropy(torch, labels))
    if m.category == "semantic_segmentation":  # the lit half of the image, left then right
        labels = torch.zeros(rows, side, side, dtype=torch.long)
        labels[0, :, : side // 2] = labels[1, :, side // 2 :] = 1
        x = 0.2 * torch.rand(rows, channels, side, side) + labels[:, None]

        def scores(out):
            return fn.interpolate(out, size=(side, side), mode="bilinear")
        return Problem(
            call,
            lambda out: fn.cross_entropy(scores(out), labels),
            0.5,
            lambda out: (scores(out).argmax(dim=1) != labels).float().mean(),
        )
    if m.category == "object_detection":
        return _yolo_grid(torch, m, call, rows)
    points = (0.1 + 0.8 * torch.rand(rows, m.num_feature_points, 2)) * side

    def distance(guess):
        return (guess - points).norm(dim=-1).mean()

    blind = distance(points.mean(dim=0))
    if m.model_type != "heatmap":  # x and y alone: the visibility trains nothing here
        return Problem(
            call, lambda out: fn.mse_loss(out[..., :2], points), blind, lambda out: distance(out[..., :2])
        )
    axis = torch.arange(side)
    x_part = torch.exp(-((axis - points[..., :1]) ** 2) / 8)
    y_part = torch.exp(-((axis - points[..., 1:]) ** 2) / 8)
    peaks = y_part[..., :, None] * x_part[..., None, :]

    def peak_distance(out):
        cell = out.flatten(2).argmax(dim=-1)
        return distance(torch.stack([cell % side, cell // side], dim=-1))

    return Problem(call, lambda out: ((out - peaks) ** 2).sum() / len(points), blind, peak_distance)


def _yolo_grid(torch, m, call, rows: int) -> Problem:
    """One object in the middle cell: its class, then objectness, then x, y, w, h, the
    order the platform builds (tests/test_yolo_folder_losses.py holds it to the SDK)."""
    path = pathlib.Path(m.__file__).parent / "loss.py"
    spec = importlib.util.spec_from_file_location(f"learns_{path.parent.name}_loss", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    classes, criterion = m.output_classes, module.Custom_loss()
    target = torch.zeros(rows, 7, 7, classes + 10)
    target[:, 3, 3, classes] = 1
    target[torch.arange(rows), 3, 3, classes - 1 - torch.arange(rows)] = 1
    target[:, 3, 3, classes + 1 : classes + 5] = 0.1 + 0.8 * torch.rand(rows, 4)
    cell = target[:, 3, 3]
    parts = (slice(0, classes), slice(classes + 1, classes + 5))

    def error(out):  # of the class and the box, the one further from learned
        got = out.reshape(target.shape)[:, 3, 3]
        off = [(got[:, p] - cell[:, p]).abs().mean() for p in parts]
        blind = [(cell[:, p] - cell[:, p].mean(dim=0)).abs().mean() for p in parts]
        return max(o / b for o, b in zip(off, blind))

    return Problem(call, lambda out: criterion(out, target), 1.0, error)


def _detector(torch, m, model) -> Problem:
    """Two images, each with one lit square of its own place, colour and class. The boxes
    do not overlap, so no one answer is right for both: the blind error is 1."""
    side, images, targets = m.image_size, [], []
    keypoints = m.category == "keypoint_detection"
    for i, (low, high) in enumerate(((0.1, 0.45), (0.5, 0.9))):
        box = torch.tensor([[low, low, high, high]]) * side
        image = 0.2 * torch.rand(3, side, side)
        image[i, int(low * side) : int(high * side), int(low * side) : int(high * side)] = 1.0
        target = {"boxes": box, "labels": torch.tensor([i % m.output_classes + 1])}
        if keypoints:
            inside = low + (high - low) * 0.99 * torch.rand(1, m.num_feature_points, 2)
            target["keypoints"] = torch.cat([inside * side, torch.ones_like(inside[..., :1])], dim=-1)
        images.append(image)
        targets.append(target)
    resize = getattr(model, "transform", None)
    if getattr(resize, "min_size", None) and not getattr(resize, "fixed_size", None):
        resize.min_size, resize.max_size = (side,), side
    points = torch.cat([t["keypoints"][..., :2] for t in targets]) if keypoints else None

    def judge(net):
        net.eval()
        for part in net.modules():  # a few steps do not give the running statistics
            if isinstance(part, torch.nn.modules.batchnorm._BatchNorm):
                part.train()
        with torch.no_grad():
            found = net(images)
        net.train()
        errors = []
        for i, (got, want) in enumerate(zip(found, targets)):
            if not len(got["scores"]):
                errors.append(1.0)
                continue
            best = got["scores"].argmax()
            if keypoints:
                blind = (points[i] - points.mean(dim=0)).norm(dim=-1).mean()
                errors.append(float((got["keypoints"][best, :, :2] - points[i]).norm(dim=-1).mean() / blind))
                continue
            a, b = got["boxes"][best], want["boxes"][0]
            shared = (torch.minimum(a[2:], b[2:]) - torch.maximum(a[:2], b[:2])).clamp(min=0).prod()
            union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - shared
            right = got["labels"][best] == want["labels"][0]
            errors.append(1 - float(shared / union) if right else 1.0)
        return max(errors)

    return Problem(lambda net: net(images, targets), lambda losses: sum(losses.values()), 1.0, judge=judge)


def _problem(torch, m, model) -> Problem:
    if getattr(m, "model_type", "") in DETECTORS:
        return _detector(torch, m, model)
    if hasattr(m, "image_size"):
        return _image(torch, m, model)
    return (_table if m.category in LIGHT else _text)(torch, m, model)


def _overfit(torch, build, problem_of, rate: float, limit: int, seed: int) -> tuple[int | None, float, float]:
    """``(steps, lowest error, bar)``; ``steps`` is None when the bar was not reached."""
    torch.manual_seed(seed)
    model = build()
    _quiet(torch, model)
    model.train()
    problem = problem_of(model)
    weights = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(weights, lr=rate)
    bar, lowest = None, math.inf
    for step in range(limit + 1):
        output = error = None
        if problem.judge is None:
            output = problem.call(model)
            error = float(problem.error(output).detach())
        elif step % DETECTOR_EVERY == 0:
            error = problem.judge(model)
        if error is not None:
            if bar is None:
                bar = SHARE * min(error, problem.blind)
            lowest = min(lowest, error)
            if error <= bar:
                return step, lowest, bar
            if not math.isfinite(error):
                break
        loss = problem.loss(problem.call(model) if output is None else output)
        assert loss.requires_grad, "the loss reaches no parameter"
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        optimizer.step()
    return None, lowest, bar


def assert_learns(torch, name: str, kind: str, build, problem_of, seed: int = 0) -> None:
    rates, limit = OWN_RATES.get(name) or RATES.get(kind, DEFAULT_RATES)
    tried = []
    for rate in rates:
        steps, lowest, bar = _overfit(torch, build, problem_of, rate, limit, seed)
        if steps is not None:
            print(f"LEARNS {name} seed {seed}: {steps} of {limit} steps at rate {rate} ({len(tried)} failed)")
            return
        tried.append(f"rate {rate}: {lowest:.3g}, needs {bar:.3g}")
    raise AssertionError(f"{name} {FAILURE} in {limit} steps; {'; '.join(tried)}")


@pytest.mark.parametrize("row", _params())
def test_a_template_overfits_one_tiny_batch(row: dict) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    path = ZOO / f"{row['id']}.py"
    small = _shrunk(row)
    module = _load(path, small, row["id"])
    seed = int(os.environ.get("MODEL_ZOO_LEARN_SEED", "0"))
    assert_learns(
        torch,
        row["id"],
        "object_detection" if row["model_type"] in DETECTORS else row["category"],
        lambda: _build(module),
        lambda model: _problem(torch, module, model),
        seed,
    )


def test_the_parts_train_every_indexed_template_once() -> None:
    rows = _rows()
    assert {r["category"] for r in rows} == {p.parent.name for p in ZOO.glob("*/pytorch")}
    for count in (1, 3, 7):
        parts = [_selected(rows, (i, count)) for i in range(1, count + 1)]
        assert sorted(r["id"] for part in parts for r in part) == [r["id"] for r in rows]
    assert {r["category"] for r in _selected(rows, None)} == set(LIGHT)
    trained = {r["id"] for r in rows if r["params"] <= SIZE_LIMIT}
    assert set(NOT_LEARNING) | set(OWN_RATES) | set(OWN_SMALL) <= trained


@pytest.mark.parametrize("value", ["", "0/3", "4/3", "3"])
def test_a_part_that_does_not_exist_is_refused(value) -> None:
    with pytest.raises(AssertionError, match="is not I/N"):
        _part(value)


#: A forward pass per defect that a training step alone does not show.
DEFECTS = {
    "reads positions off an argmax": "return self.head(x).unflatten(1, (K, SIDE)).argmax(-1).float()",
    "returns positions as a share of the image": "return self.head(x).unflatten(1, (K, SIDE)).softmax(-1) @ axis / SIDE",
    "is detached": "return (self.head(x).unflatten(1, (K, SIDE)).softmax(-1) @ axis).detach()",
    "ignores its input": "return self.head(x * 0).unflatten(1, (K, SIDE)).softmax(-1) @ axis",
}
SOUND = "return self.head(x).unflatten(1, (K, SIDE)).softmax(-1) @ axis"

_TOY = '''
import torch

category, main_class, model_type = "keypoint_detection", "MyModel", ""
image_size = SIDE = 32
num_feature_points = 2
K = 2 * num_feature_points
axis = torch.arange(SIDE).float()


class MyModel(torch.nn.Module):
    """x and y of every keypoint, as the mean of a distribution over the pixels; the
    third value, the visibility, always trains."""

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * SIDE * SIDE, K * SIDE))
        self.visibility = torch.nn.Parameter(torch.zeros(1))

    def positions(self, x):
        BODY

    def forward(self, x):
        points = self.positions(x).unflatten(1, (-1, 2))
        return torch.cat([points, self.visibility.expand(*points.shape[:2], 1)], dim=-1)
'''


def _learn_toy(tmp_path: pathlib.Path, body: str) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    path = tmp_path / "toy.py"
    path.write_text(_TOY.replace("BODY", body), encoding="utf-8")
    module = _load(path, {})
    assert_learns(torch, "toy", module.category, lambda: _build(module), lambda m: _problem(torch, module, m))


def test_guard_passes_a_sound_model(tmp_path) -> None:
    _learn_toy(tmp_path, SOUND)


@pytest.mark.parametrize("defect", DEFECTS)
def test_guard_rejects_a_model_that(defect: str, tmp_path) -> None:
    with pytest.raises(AssertionError, match=FAILURE):
        _learn_toy(tmp_path, DEFECTS[defect])

"""Each YOLO folder template's loss reads the target the way the platform builds it.

Per cell the target is one value per class, then box slot 0 (objectness, x, y,
w, h), then box slot 1, left empty. The targets here come from the SDK's own
``_yolo_label_matrix``, so a loss that reads another order fails: the values
are worked out by hand, every channel the target fills in an object's cell must
get a gradient that moves it towards the target, and a perfect prediction must
score the minimum.

The SDK is installed only in the sdk-upload CI job (``MODEL_ZOO_SDK_UPLOAD=1``);
there a missing SDK is an error, elsewhere this module skips.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import pathlib

import pytest

torch = pytest.importorskip("torch")
if os.environ.get("MODEL_ZOO_SDK_UPLOAD") == "1":
    detection_utils = importlib.import_module("tracebloc.utils.detection_utils")
else:
    detection_utils = pytest.importorskip("tracebloc.utils.detection_utils")

ROOT = pathlib.Path(__file__).resolve().parents[1]
OD = ROOT / "model_zoo" / "object_detection" / "pytorch"
TEMPLATES = ("yolo_v1", "yolo_v5", "yolo_v8")
S, B, C = 7, 2, 3


def _loss(template):
    path = OD / template / "loss.py"
    spec = importlib.util.spec_from_file_location(f"_yolo_loss_{template}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    loss_fn = module.Custom_loss()
    assert (loss_fn.C, loss_fn.B) == (C, B)
    return loss_fn


def _target(*boxes):
    """The SDK's target for ``boxes`` of ``[class, x, y, w, h]``, batch of one."""
    matrix = detection_utils._yolo_label_matrix(torch.tensor(boxes, dtype=torch.float32), S, B, C)
    return matrix.unsqueeze(0)


def _filled_channels(target, i, j):
    """The channels of cell (i, j) the target fills: classes, objectness, box slot 0."""
    assert target[0, i, j, C] == 1
    return list(range(C + 5))


# An object of class 2 centred in cell (3, 3): x, y = 0.5 in the cell, and
# w, h = 0.2, 0.4 of the image, which the SDK writes as 1.4, 2.8 cells. A second
# object of class 0 in cell (1, 5), predicted perfectly.
OBJECT = [2, 0.5, 0.5, 0.2, 0.4]
SECOND = [0, 5.5 / 7, 1.25 / 7, 0.1, 0.1]


def _hand_prediction(target):
    pred = target.clone()
    pred[0, 3, 3, C + 1] += 0.1  # x off by 0.1
    pred[0, 3, 3, C + 3] = 1.0  # w: 1.0 against 1.4
    pred[0, 3, 3, C] = 0.8  # objectness: 0.8 against 1
    pred[0, 3, 3, 0] = 0.3  # class 0: 0.3 against 0
    pred[0, 3, 3, C + 5] = 0.2  # slot 1's objectness
    pred[0, 0, 0, C] = 0.4  # objectness in an empty cell
    return pred


def test_the_sdk_target_is_the_layout_the_losses_read():
    target = _target(OBJECT, SECOND)
    cell = target[0, 3, 3]
    assert cell[:C].tolist() == [0, 0, 1]
    assert cell[C] == 1
    assert torch.allclose(cell[C + 1 : C + 5], torch.tensor([0.5, 0.5, 1.4, 2.8]))
    assert torch.all(cell[C + 5 :] == 0)
    assert target[0, 1, 5, 0] == 1 and target[0, 1, 5, C] == 1


def test_yolo_v1_loss_matches_the_hand_value():
    target = _target(OBJECT, SECOND)
    loss = _loss("yolo_v1")(_hand_prediction(target), target)
    box = 5.0 * (0.1**2 + (1.0 - math.sqrt(1.4)) ** 2)
    conf = (0.8 - 1.0) ** 2
    noobj = 0.5 * (0.4**2 + 0.2**2)
    cls = 0.3**2
    assert float(loss) == pytest.approx(box + conf + noobj + cls, rel=1e-5)


@pytest.mark.parametrize("template", ["yolo_v5", "yolo_v8"])
def test_yolo_v5_v8_loss_matches_the_hand_value(template):
    target = _target(OBJECT, SECOND)
    loss = _loss(template)(_hand_prediction(target), target)
    box = 5.0 * (0.1**2 + (1.0 - 1.4) ** 2)
    obj = 1.0 * (0.8 - 1.0) ** 2
    noobj = 0.2 * (0.4**2 + 0.2**2)
    cls = 0.5 * 0.3**2
    assert float(loss) == pytest.approx(box + obj + noobj + cls, rel=1e-5)


@pytest.mark.parametrize("label", range(C))
@pytest.mark.parametrize("template", TEMPLATES)
def test_every_filled_channel_moves_towards_the_target(template, label):
    target = _target([label, 0.5, 0.5, 0.2, 0.4])
    torch.manual_seed(label)
    # Inside (0, 1): yolo_v1's model ends in a sigmoid.
    pred = (0.1 + 0.8 * torch.rand_like(target)).requires_grad_(True)
    loss_fn = _loss(template)
    loss_fn(pred, target).backward()
    grad = pred.grad[0, 3, 3]
    p, t = pred.detach()[0, 3, 3], target[0, 3, 3]
    step = 1e-3
    for ch in _filled_channels(target, 3, 3):
        assert grad[ch] != 0, f"{template}: channel {ch} gets no gradient"
        moved = p[ch] - step * grad[ch]
        assert abs(moved - t[ch]) < abs(p[ch] - t[ch]), (
            f"{template}: a step along channel {ch}'s gradient moves it away from "
            f"the target ({float(p[ch]):.3f} -> {float(moved):.3f}, target {float(t[ch]):.3f})"
        )


@pytest.mark.parametrize("template", TEMPLATES)
def test_a_perfect_prediction_scores_the_minimum(template):
    target = _target(OBJECT, SECOND)
    loss_fn = _loss(template)
    perfect = float(loss_fn(target.clone(), target))
    assert perfect == pytest.approx(0.0, abs=1e-6)
    torch.manual_seed(0)
    for _ in range(20):
        noisy = target + 0.05 * torch.randn_like(target)
        noisy = noisy.clamp(min=0.0)  # yolo_v1's model ends in a sigmoid
        assert float(loss_fn(noisy, target)) > perfect

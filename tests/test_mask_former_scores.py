"""Mask2Former and OneFormer score a class with raw mask logits, and learn from scratch.

Both templates collapse their queries into one score per class and pixel, which the
platform's cross-entropy trains. Summing class probability x sigmoid(mask logit), the
score cannot go below 0, and from random weights training drove the masks negative
until one class was never predicted. Summed over the raw mask logits, it learns.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo" / "semantic_segmentation" / "pytorch"
TEMPLATES = ("mask2former.py", "oneformer.py")
SIDE = 64
#: Steps to learn two images; both templates took 20 to 40 on seeds 0-4.
STEPS = 80


def _model(torch, name: str, seed: int = 0):
    path = ZOO / name
    spec = importlib.util.spec_from_file_location(f"mask_scores_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    build = getattr(module, "Mask2Former", None) or module._OneFormerSemantic
    torch.manual_seed(seed)
    model = build(num_classes=2, img_size=SIDE)
    for part in model.modules():  # nothing random between steps
        if isinstance(part, torch.nn.Dropout):
            part.p = 0.0
        if hasattr(part, "drop_prob"):
            part.drop_prob = 0.0
    return model


@pytest.mark.parametrize("name", TEMPLATES)
def test_a_class_score_can_be_negative(name: str) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    pytest.importorskip("transformers", reason="transformers not installed in this CI job")
    model = _model(torch, name).eval()
    with torch.no_grad():
        out = model(torch.rand(1, 3, SIDE, SIDE, generator=torch.Generator().manual_seed(1)))
    assert float(out.min()) < 0, f"{name}: the lowest class score of a fresh model is {float(out.min()):.3g}"


@pytest.mark.parametrize("name", TEMPLATES)
def test_two_images_are_learned_from_random_weights(name: str) -> None:
    """One image lit on its left half, one on its right; the lit half is class 1."""
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    pytest.importorskip("transformers", reason="transformers not installed in this CI job")
    model = _model(torch, name).train()
    labels = torch.zeros(2, SIDE, SIDE, dtype=torch.long)
    labels[0, :, : SIDE // 2] = labels[1, :, SIDE // 2 :] = 1
    x = 0.2 * torch.rand(2, 3, SIDE, SIDE, generator=torch.Generator().manual_seed(100)) + labels[:, None]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    wrong = []
    for _ in range(STEPS):
        out = model(x)
        wrong.append(float((out.argmax(dim=1) != labels).float().mean()))
        if wrong[-1] <= 0.1:
            break
        loss = torch.nn.functional.cross_entropy(out, labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    with torch.no_grad():
        predicted = model.eval()(x).argmax(dim=1)
    share = float((predicted != labels).float().mean())
    assert share <= 0.1, (
        f"{name}: {share:.2f} of the pixels predicted wrong after {len(wrong)} steps "
        f"(an answer that ignores the image gets 0.5); wrong in training by step: {wrong[::10]}"
    )

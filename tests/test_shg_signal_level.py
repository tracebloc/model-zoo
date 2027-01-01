"""A stacked hourglass keeps its signal level from one hourglass to the next.

Each level of an hourglass joins an upsampled branch and a skip branch that both
carry the whole signal. Summed, they doubled it at every level, and eight hourglasses
in a row took a fresh model's output to hundreds of thousands: ``shg`` predicted
keypoints that far off and could not learn. The branches are averaged, which keeps
every parameter, so a fresh model's output has the size of its targets.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo" / "keypoint_detection" / "pytorch"
#: The template, and the largest mean output a fresh model may give: ``shg`` predicts
#: pixel positions inside the image, ``shg_heatmap`` heatmaps that peak at 1.
TEMPLATES = {"shg.py": "image_size", "shg_heatmap.py": 10.0}
#: Growth of the mean signal from the first hourglass to the last. Averaged branches
#: stay under 2; summed ones reached about 10^5.
GROWTH = 4.0


def _load(name: str):
    path = ZOO / name
    spec = importlib.util.spec_from_file_location(f"shg_level_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fresh_forward(torch, module):
    """A fresh model's output for two images, and the mean signal after each hourglass."""
    torch.manual_seed(0)
    model = getattr(module, module.main_class)()
    levels = []
    for hourglass in model.hourglasses:
        hourglass.register_forward_hook(lambda _m, _i, out: levels.append(float(out.abs().mean())))
    side = module.image_size
    with torch.no_grad():
        out = model(torch.randn(2, 3, side, side, generator=torch.Generator().manual_seed(1)))
    return out, levels


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_a_fresh_output_has_the_size_of_its_targets(name: str) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    module = _load(name)
    out, levels = _fresh_forward(torch, module)

    bound = TEMPLATES[name]
    bound = float(getattr(module, bound)) if isinstance(bound, str) else bound
    size = float(out.abs().mean())
    assert size < bound, f"{name}: a fresh model's mean output is {size:.3g}, its targets stay under {bound:g}"
    assert levels[-1] < GROWTH * levels[0], (
        f"{name}: the mean signal grows from {levels[0]:.3g} after the first hourglass "
        f"to {levels[-1]:.3g} after hourglass {len(levels)}"
    )

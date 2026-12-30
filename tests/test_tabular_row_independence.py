"""A tabular template's prediction depends on its row, never on its batch.

The platform feeds a PyTorch tabular model a 2-D ``(batch, features)`` tensor
and shuffles the training loader, so a template that lets one row's value reach
another row's output gives the same row a different prediction on every epoch,
and a different one again at evaluation.

That is not hypothetical. ``tabular_regression/pytorch/rnn.py`` passed its 2-D
batch straight to ``nn.RNN``, which reads a 2-D input as an UNBATCHED
``(seq_len, input_size)`` sequence: the rows of the batch became the timesteps
of one sequence, and row i's output was a function of rows 0..i. The batched
and single-row forwards differed by 3.5e-02.

Eval mode, so dropout cannot explain a difference, and one build per template,
so the two forwards share weights.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"

#: Float32 noise between a batched forward and a single-row one. Measured: every
#: template here sits at or below 3.6e-07, and the rnn.py defect at 3.5e-02.
TOLERANCE = 1e-05

CATEGORIES = ("tabular_classification", "tabular_regression", "time_to_event_prediction")


def _templates() -> list[pathlib.Path]:
    out = []
    for category in CATEGORIES:
        for path in sorted((ZOO / category / "pytorch").glob("*.py")):
            if re.search(r'^\s*framework\s*=\s*["\']pytorch["\']', path.read_text(), re.M):
                out.append(path)
    return out


def _load(path: pathlib.Path):
    name = re.sub(r"\W", "_", f"row_independence_{path.relative_to(ZOO)}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build(module):
    entry = getattr(module, "main_class", None) or module.main_method
    return getattr(module, entry)()


def _rows(torch, module, n: int):
    """One batch of ``n`` rows, in the shape the template declares."""
    sequence_length = getattr(module, "sequence_length", None)
    if sequence_length:
        return torch.randn(n, sequence_length, module.num_feature_points)
    return torch.randn(n, module.num_feature_points)


def test_templates_were_found() -> None:
    """Guard the guard: the scan below drives the parametrization, so an empty
    scan would pass this file on nothing at all."""
    found = _templates()
    assert len(found) >= 12, [str(p.relative_to(ZOO)) for p in found]


@pytest.mark.parametrize("path", _templates(), ids=lambda p: str(p.relative_to(ZOO)))
def test_prediction_does_not_depend_on_the_batch(path: pathlib.Path) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    torch.manual_seed(0)
    module = _load(path)
    model = _build(module).eval()

    rows = _rows(torch, module, 6)
    with torch.no_grad():
        batched = model(rows)
        alone = torch.cat([model(rows[i : i + 1]) for i in range(len(rows))])

    drift = (batched - alone).abs().max().item()
    assert drift <= TOLERANCE, (
        f"{path.relative_to(ZOO)}: a row's output moves by {drift:.3e} when the "
        "row is batched with others; the batch is leaking across rows"
    )


def test_guard_rejects_a_model_that_mixes_rows(tmp_path) -> None:
    """The guard, shown going red: a model that subtracts the batch mean."""
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")

    class MixesRows(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 1)

        def forward(self, x):
            return self.linear(x - x.mean(dim=0, keepdim=True))

    model = MixesRows().eval()
    rows = torch.randn(6, 4)
    with torch.no_grad():
        batched = model(rows)
        alone = torch.cat([model(rows[i : i + 1]) for i in range(len(rows))])
    assert (batched - alone).abs().max().item() > TOLERANCE

"""A template that declares no sequence axis must not build a recurrent layer.

A table row is one observation: nothing in it is ordered in time. An `nn.RNN`
or `nn.LSTM` over such a row has one timestep, which makes its hidden-to-hidden
weights unreachable, and a 2-D input makes PyTorch read the batch itself as the
sequence, so the rows of a batch become each other's history.

`sequence_length` is the declaration that there IS an axis to recur over --
`time_series_*` and the longitudinal time-to-event templates carry it. Without
it, a recurrence has nothing to recur over, and a dense layer is the honest
shape.

Two guards: a scan of every pytorch template's source, and a built-model check
over the categories whose templates are small enough to build here.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"

#: `torch.nn`'s recurrent layers, as a template spells them.
RECURRENT = ("RNN", "LSTM", "GRU", "RNNCell", "LSTMCell", "GRUCell", "RNNBase")

#: Built and inspected, not only read: their templates are small.
ROW_CATEGORIES = ("tabular_classification", "tabular_regression", "time_to_event_prediction")


def _templates() -> list[pathlib.Path]:
    return sorted(p for p in ZOO.rglob("*.py") if "pytorch" in p.parts)


def _row_templates() -> list[pathlib.Path]:
    return sorted(
        p
        for p in _templates()
        if p.parts[len(ZOO.parts)] in ROW_CATEGORIES
    )


def declares_a_sequence(source: str) -> bool:
    """``sequence_length = <n>`` at module level: the axis to recur over."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "sequence_length" for t in node.targets
        ):
            return True
    return False


def recurrent_calls(source: str) -> list[str]:
    """``nn.LSTM:16`` for every recurrent layer the source builds."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            made = ast.unparse(node.func)
            if made.rsplit(".", 1)[-1] in RECURRENT:
                found.append(f"{made}:{node.lineno}")
    return found


@pytest.mark.parametrize("path", _templates(), ids=lambda p: str(p.relative_to(ZOO)))
def test_a_recurrence_has_a_sequence_to_run_over(path: pathlib.Path) -> None:
    source = path.read_text(encoding="utf-8")
    built = recurrent_calls(source)
    if not built:
        return
    assert declares_a_sequence(source), (
        f"{path.relative_to(ZOO)}: builds {built} but declares no sequence_length, so there "
        "is no axis to recur over; use a dense layer"
    )


@pytest.mark.parametrize("path", _row_templates(), ids=lambda p: str(p.relative_to(ZOO)))
def test_no_row_model_holds_a_recurrent_module(path: pathlib.Path) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    source = path.read_text(encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"rows_{path.parent.parent.name}_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if getattr(module, "sequence_length", None) is not None:
        pytest.skip("declares a sequence axis")

    torch.manual_seed(0)
    entry = getattr(module, "main_class", None) or module.main_method
    model = getattr(module, entry)()
    if not isinstance(model, torch.nn.Module):
        pytest.skip("not a torch module")
    held = [
        f"{name or '<root>'}: {type(child).__name__}"
        for name, child in model.named_modules()
        if isinstance(child, torch.nn.RNNBase)
    ]
    assert not held, f"{path.relative_to(ZOO)}: recurrent modules over rows that are not a sequence: {held}"


def test_the_scan_reads_a_declaration_and_a_call() -> None:
    """The scan itself, on sources it is handed."""
    recurrent = "import torch.nn as nn\nclass M:\n    def __init__(self):\n        self.r = nn.LSTM(4, 8)\n"
    assert recurrent_calls(recurrent) == ["nn.LSTM:4"]
    assert not declares_a_sequence(recurrent)
    assert declares_a_sequence("sequence_length = 10\n" + recurrent)
    assert not recurrent_calls("import torch.nn as nn\nx = nn.Linear(4, 8)\n")

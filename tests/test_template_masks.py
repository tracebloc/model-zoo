"""Padding never reaches a template's answer, and no causal template reads ahead.

Every text template of the index, in eval mode:

* the tokens under ``attention_mask == 0`` are replaced: the output at the real
  positions stays the same. The hidden tokens sit between real ones, because a causal
  template cannot see tokens after the last real one, whatever its padding mask does;
* padding is added at the end: the output at the real positions stays the same;
* a causal or seq2seq template is given another last token: the output before it stays
  the same.

Every time-series classifier: zero steps added at the end leave the answer the same,
and the answer does not grow with the number of steps.

Each check also shows that its change is one the template reacts to when it is allowed
to see it, so a template that ignores its input does not pass.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re

import pytest

torch = pytest.importorskip("torch")

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"

#: Largest drift that is still rounding, relative to the largest output. A longer batch
#: is added up in another order, so it is not bit for bit the same.
TOLERANCE = 1e-04

#: Tokens in a row, the ones the mask hides, and the ones it does not.
LENGTH = 16
HIDDEN = slice(6, 10)
REAL = [i for i in range(LENGTH) if i not in range(*HIDDEN.indices(LENGTH))]

LOOKS_BACK_ONLY = ("causal_language_modeling", "seq2seq")

#: How much larger the answer to 60 steps may be than the answer to 2. An average gives
#: about 1; a sum gives 30.
MAX_GROWTH = 8


def _rows() -> list[dict]:
    rows = json.loads((ZOO / "index.v1.json").read_text())["templates"]
    return [r for r in rows if r["framework"] == "pytorch" and r["upload"].endswith(".py")]


def _is_text(row: dict) -> bool:
    return bool(re.search(r"^tokenizer_file\s*=", (ZOO / row["upload"]).read_text(), re.M))


TEXT = [r["upload"] for r in _rows() if _is_text(r)]
CAUSAL = [r["upload"] for r in _rows() if r["category"] in LOOKS_BACK_ONLY]
SERIES = [r["upload"] for r in _rows() if r["category"] == "time_series_classification"]


def _load(upload: str):
    """``(module, model)``, in eval mode. A weight that starts at zero is filled, or a
    zeroed head would give the same answer to every input."""
    name = "masks_" + re.sub(r"\W", "_", upload)
    spec = importlib.util.spec_from_file_location(name, ZOO / upload)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(0)
    model = getattr(module, getattr(module, "main_class", None) or module.main_method)()
    for parameter in model.parameters():
        if parameter.ndim > 1 and not parameter.any():
            torch.nn.init.normal_(parameter, std=0.02)
    return module, model.eval()


def _run(model, *args, **inputs):
    """The tensor a trainer reads from the output."""
    with torch.no_grad():
        out = model(*args, **inputs)
    if torch.is_tensor(out):
        return out
    logits = getattr(out, "logits", None)
    return out.last_hidden_state if logits is None else logits


def _drift(one, other) -> float:
    """The largest difference, relative to the largest output."""
    assert one.shape == other.shape, (tuple(one.shape), tuple(other.shape))
    assert one.isfinite().all() and other.isfinite().all(), "an output is not finite"
    return ((one - other).abs().max() / one.abs().max()).item()


def _tokens() -> tuple:
    """Two batches of ordinary tokens, in the smallest vocabulary, that differ in every
    position."""
    ids = torch.randint(5, 14, (2, LENGTH), generator=torch.Generator().manual_seed(0))
    return ids, ids + 9


def test_the_index_names_templates_of_each_kind():
    assert TEXT and SERIES
    assert {u.split("/")[0] for u in CAUSAL} == set(LOOKS_BACK_ONLY)
    assert set(CAUSAL) <= set(TEXT), "a causal template with no tokenizer_file is not tested for padding"


@pytest.mark.parametrize("upload", TEXT)
def test_padding_does_not_reach_the_real_positions(upload):
    module, model = _load(upload)
    ids, other = _tokens()
    # The decoder's own tokens stay as they are: the mask is the source's.
    decoder = {"decoder_input_ids": ids} if module.category == "seq2seq" else {}

    def at_real(tokens, mask):
        out = _run(model, input_ids=tokens, attention_mask=mask, **decoder)
        per_token = out.ndim == 3 and not decoder
        return out[:, REAL] if per_token else out

    hidden = torch.ones_like(ids)
    hidden[:, HIDDEN] = 0
    replaced = ids.clone()
    replaced[:, HIDDEN] = other[:, HIDDEN]
    answer = at_real(ids, hidden)
    drift = _drift(answer, at_real(replaced, hidden))
    assert drift <= TOLERANCE, f"replacing hidden tokens moved the output by {drift:.1e}"
    visible = torch.ones_like(ids)
    seen = _drift(at_real(ids, visible), at_real(replaced, visible))
    assert seen > TOLERANCE, "the same tokens change nothing when they are not hidden"

    pad = getattr(getattr(model, "config", None), "pad_token_id", None) or 0
    longer = torch.nn.functional.pad(ids, (0, 8), value=pad)
    drift = _drift(answer, at_real(longer, torch.nn.functional.pad(hidden, (0, 8))))
    assert drift <= TOLERANCE, f"padding at the end moved the output by {drift:.1e}"


@pytest.mark.parametrize("upload", CAUSAL)
def test_no_output_depends_on_a_later_token(upload):
    module, model = _load(upload)
    ids, other = _tokens()
    changed = torch.cat([ids[:, :-1], other[:, -1:]], dim=1)

    def run(tokens):
        if module.category == "seq2seq":
            return _run(model, input_ids=ids, decoder_input_ids=tokens)
        return _run(model, input_ids=tokens, attention_mask=torch.ones_like(tokens))

    one, two = run(ids), run(changed)
    drift = _drift(one[:, :-1], two[:, :-1])
    assert drift <= TOLERANCE, f"the last token moved the output before it by {drift:.1e}"
    assert _drift(one[:, -1], two[:, -1]) > TOLERANCE, "the last token changes nothing"


def _series(module, steps: int):
    generator = torch.Generator().manual_seed(0)
    return torch.randn(8, steps, module.num_feature_points, generator=generator)


@pytest.mark.parametrize("upload", SERIES)
def test_zero_steps_at_the_end_of_a_series_are_ignored(upload):
    module, model = _load(upload)
    x = _series(module, 40)
    answer = _run(model, x)
    drift = _drift(answer, _run(model, torch.nn.functional.pad(x, (0, 0, 0, 20))))
    assert drift <= TOLERANCE, f"zero steps at the end moved the output by {drift:.1e}"
    more = torch.cat([x, _series(module, 20)], dim=1)
    assert _drift(answer, _run(model, more)) > TOLERANCE, "20 more real steps change nothing"


@pytest.mark.parametrize("upload", SERIES)
def test_the_answer_does_not_grow_with_the_number_of_steps(upload):
    module, model = _load(upload)
    x = _series(module, 60)
    growth = (_run(model, x).norm() / _run(model, x[:, :2]).norm()).item()
    assert growth < MAX_GROWTH, f"60 steps give an answer {growth:.0f} times that of 2"

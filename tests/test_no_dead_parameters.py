"""No template carries a trainable parameter that cannot be trained.

A parameter whose gradient is always zero is dead weight: it is averaged
across edges every federated round and stored in every weight file, and it is
invisible -- the template constructs, takes a training step, and passes every
other test in this suite. Four templates shipped that way, found by a review
rather than by CI: CPN builds a feature pyramid and reads one level of it
(2,229,760 values untouched), the stacked hourglasses compute eight output
heads and return one, and three recurrent templates feed their layer a
length-1 sequence, where the recurrent weight only ever multiplies a zero
state.

ONE BACKWARD, NO LOSS. The check sums the squares of the model's output
tensors and backwards that, so it needs an INPUT per category and not a label
convention: anything the output depends on receives a gradient, and anything
else is unreachable from the output by construction.

Object detection is left to its own guards (``tests/test_od_*.py``), which
already assert this per model on the real loss path.
"""

from __future__ import annotations

import importlib.util
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"

#: Build-and-backward is RAM, and CI runners are small. Above this the template
#: is skipped rather than silently dropped -- the skip is reported.
MAX_PARAMETERS = 70_000_000

#: Categories whose templates this file builds. Object detection has its own.
SKIP_CATEGORIES = {"object_detection"}

#: An R-CNN refuses a forward in train mode without targets, and its target
#: contract is the engine's, not this file's. ``test_od_*`` covers that family.
SKIP_MODEL_TYPES = {"rcnn"}

#: Templates with a known dead parameter, each with the ticket that decides what
#: to do about it. An entry is a debt, not a dispensation: the test fails when a
#: listed template turns out to be clean, so a fix removes its line here.
KNOWN_DEAD = {
    # TODO(tracebloc/model-zoo#772): the FPN's finer levels never reach the head.
    "keypoint_detection/pytorch/cpn.py": 12,
    "keypoint_detection/pytorch/cpn_heatmap.py": 12,
    # TODO(tracebloc/model-zoo#772): the FPN levels the head never reads.
    "keypoint_detection/pytorch/faster_rcnn_sppe.py": 6,
    # TODO(tracebloc/model-zoo#773): computed heads and inert recurrences.
    "keypoint_detection/pytorch/shg.py": 14,
    "keypoint_detection/pytorch/shg_heatmap.py": 14,
    "tabular_classification/pytorch/lstm.py": 1,
    "tabular_classification/pytorch/rnn.py": 1,
    "time_series_forecasting/pytorch/bidirectional_lstm.py": 1,
    # Upstream transformers builds tensors its forward does not read at this
    # config (a level embedding, a trailing layernorm, a loss temperature).
    # Not the template's to fix; listed so a change upstream is noticed.
    "semantic_segmentation/pytorch/mask2former.py": 3,
    "semantic_segmentation/pytorch/oneformer.py": 15,
    # ESM-2's contact head, which sequence classification does not read.
    "multi_label_text_classification/pytorch/esm2_35m.py": 2,
    "text_regression/pytorch/esm2_35m.py": 2,
}


def _templates() -> list[pathlib.Path]:
    out = []
    for path in sorted(ZOO.rglob("*.py")):
        if path.parts[len(ZOO.parts)] in SKIP_CATEGORIES:
            continue
        if re.search(r'^\s*framework\s*=\s*["\']pytorch["\']', path.read_text(), re.M):
            out.append(path)
    return out


def _load(path: pathlib.Path):
    name = re.sub(r"\W", "_", f"dead_parameters_{path.relative_to(ZOO)}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _inputs(torch, module, model, path: pathlib.Path):
    """One tiny batch -- ``(args, kwargs)`` -- in the shape the template's header declares."""
    category = path.parts[len(ZOO.parts)]
    batch = 2
    if hasattr(module, "image_size"):
        channels = getattr(module, "input_channels", 3)
        size = module.image_size
        if category == "semantic_segmentation":
            size = min(size, 128)
        return (torch.rand(batch, channels, size, size),), {}
    if getattr(module, "tokenizer_file", None) or category == "seq2seq":
        length = min(getattr(module, "sequence_length", 64), 64)
        # The built model's own vocabulary where it has one: a template that
        # inlines its config (ESM-2 has 33 tokens) declares none at module level,
        # and an id past the embedding table is an IndexError, not a dead parameter.
        declared = getattr(getattr(model, "config", None), "vocab_size", None)
        ceiling = min(declared or getattr(module, "vocab_size", None) or 1000, 1000)
        ids = torch.randint(1, ceiling, (batch, length))
        mask = torch.ones_like(ids)
        mask[1, length // 2 :] = 0
        # An encoder-decoder scores its decoder from its own input sequence.
        if category == "seq2seq":
            return (ids, mask), {"decoder_input_ids": ids}
        return (ids, mask), {}
    sequence_length = getattr(module, "sequence_length", None)
    if sequence_length:
        return (torch.randn(batch, sequence_length, module.num_feature_points),), {}
    return (torch.randn(batch, module.num_feature_points),), {}


def _tensors(output):
    """Every float tensor in a model output, whatever shape the output takes."""
    import torch

    if torch.is_tensor(output):
        return [output] if output.is_floating_point() else []
    if hasattr(output, "to_tuple"):
        output = output.to_tuple()
    if isinstance(output, dict):
        output = list(output.values())
    if isinstance(output, (list, tuple)):
        return [t for item in output for t in _tensors(item)]
    return []


def test_templates_were_found() -> None:
    """Guard the guard: the scan drives the parametrization below."""
    found = _templates()
    assert len(found) >= 100, len(found)
    for rel in KNOWN_DEAD:
        assert (ZOO / rel) in found, f"{rel} is listed as known-dead but is not scanned"


@pytest.mark.parametrize("path", _templates(), ids=lambda p: str(p.relative_to(ZOO)))
def test_every_trainable_parameter_can_receive_a_gradient(path: pathlib.Path) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    torch.manual_seed(0)
    module = _load(path)
    entry = getattr(module, "main_class", None) or module.main_method
    if getattr(module, "model_type", "") in SKIP_MODEL_TYPES:
        pytest.skip(f"{module.model_type} family: covered by the object-detection guards")
    model = getattr(module, entry)()
    size = sum(p.numel() for p in model.parameters())
    if size > MAX_PARAMETERS:
        pytest.skip(f"{size:,} parameters: too large to build and backward on a CI runner")

    model.train()
    args, kwargs = _inputs(torch, module, model, path)
    outputs = _tensors(model(*args, **kwargs))
    assert outputs, f"{path.relative_to(ZOO)}: the forward returned no float tensor"
    sum((tensor.float() ** 2).mean() for tensor in outputs).backward()

    dead = sorted(
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and (parameter.grad is None or not parameter.grad.any())
    )
    rel = str(path.relative_to(ZOO))
    if rel in KNOWN_DEAD:
        assert dead, f"{rel} is listed as known-dead and is now clean: remove its line"
        assert len(dead) == KNOWN_DEAD[rel], (
            f"{rel}: {len(dead)} dead parameters, the list says {KNOWN_DEAD[rel]}: {dead}"
        )
        return
    assert not dead, (
        f"{rel}: {len(dead)} trainable parameters receive no gradient and can never "
        f"train: {dead[:6]}"
    )


def test_guard_rejects_a_model_with_an_unreachable_branch() -> None:
    """The guard, shown going red, on the shape all seven real cases have."""
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    nn = torch.nn

    class BuildsWhatItDoesNotUse(nn.Module):
        def __init__(self):
            super().__init__()
            self.used = nn.Linear(4, 4)
            self.unused = nn.Linear(4, 4)

        def forward(self, x):
            return self.used(x)

    model = BuildsWhatItDoesNotUse()
    (model(torch.randn(2, 4)) ** 2).mean().backward()
    dead = sorted(
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is None or not parameter.grad.any()
    )
    assert dead == ["unused.bias", "unused.weight"]

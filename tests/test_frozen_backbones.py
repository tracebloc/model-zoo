"""A template that says its backbone is frozen trains its head and nothing else.

An unfrozen backbone still builds, trains and learns, so no other test notices one. It
costs far more memory, and it changes the pretrained part every client is meant to share.

The templates are found by their description, the first paragraph of the docstring, and
the head by ``SEED_EXCLUDED_PREFIXES``. Models are built on the meta device: a parameter
has its name and ``requires_grad`` there, but no memory.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import re

import pytest

ZOO = pathlib.Path(__file__).resolve().parents[1] / "model_zoo"


def _says_frozen(source: str) -> bool:
    description = (ast.get_docstring(ast.parse(source)) or "").split("\n\n")[0]
    return re.search(r"\bfrozen\b", description, re.IGNORECASE) is not None


FROZEN = [
    str(path.relative_to(ZOO))
    for path in sorted(ZOO.glob("*/pytorch/**/*.py"))
    if _says_frozen(path.read_text(encoding="utf-8"))
]


def _wrongly_set(model, head: tuple[str, ...]) -> list[str]:
    """Parameters that train outside the head, or do not train inside it."""
    return [name for name, p in model.named_parameters() if p.requires_grad != name.startswith(head)]


def test_the_zoo_has_a_frozen_backbone_to_check() -> None:
    assert FROZEN, "no template description says its backbone is frozen"


@pytest.mark.parametrize("name", FROZEN)
def test_only_the_head_trains(name: str) -> None:
    torch = pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(re.sub(r"\W", "_", f"frozen_{name}"), ZOO / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    head = getattr(module, "SEED_EXCLUDED_PREFIXES", ())
    assert head, f"{name} says its backbone is frozen but declares no SEED_EXCLUDED_PREFIXES"

    with torch.device("meta"):
        model = getattr(module, module.main_class)()
    names = [n for n, _ in model.named_parameters()]
    assert any(n.startswith(head) for n in names), f"{name} has no parameter under {head}"
    assert not all(n.startswith(head) for n in names), f"{name} has no parameter outside {head}"
    wrong = _wrongly_set(model, head)
    assert not wrong, f"{name}: {len(wrong)} of {len(names)} parameters are wrongly set, first {wrong[:3]}"


def test_a_thawed_backbone_and_a_frozen_head_are_found() -> None:
    nn = pytest.importorskip("torch").nn
    model = nn.ModuleDict({"backbone": nn.Linear(2, 2), "head": nn.Linear(2, 1)})
    assert _wrongly_set(model, ("head.",)) == ["backbone.weight", "backbone.bias"]
    model["backbone"].requires_grad_(False)
    assert _wrongly_set(model, ("head.",)) == []
    model["head"].requires_grad_(False)
    assert _wrongly_set(model, ("head.",)) == ["head.weight", "head.bias"]

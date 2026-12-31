"""Templates built on one pretrained checkpoint declare one licence.

A user reads a template's ``license`` to decide whether they may use its weights, so
two templates that name the same checkpoint cannot give two answers. A template with an
inlined ``CONFIG`` names its checkpoint in prose ("config for X", "weights of X"); the
name is read from there, and a ``CONFIG`` without one is an error, so a template cannot
drop out of the comparison unnoticed. Standard library only.
"""

from __future__ import annotations

import ast
import collections
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"
ARCHIVE = ROOT / "archive"

#: The licences whose authors do not allow commercial use of the weights, as ``license``
#: spells them. A template that declares one belongs in ``archive/``.
NON_COMMERCIAL = {"CC-BY-NC-4.0", "NVIDIA-Source-Code-License-for-SegFormer", "apple-amlr"}

#: "config for X", "weights of ``X``" and "config for the vision tower of X".
_NAMED = re.compile(
    r"\b(?:weights of|config for)\s+(?:the\s+[\w -]+?\s+of\s+)?`*([A-Za-z0-9][\w.-]*(?:/[\w.-]+)?)"
)


def _checkpoints(source: str) -> set[str]:
    """Every checkpoint the comments and docstrings of a template name."""
    prose = " ".join(re.sub(r"(?m)^\s*#+", " ", source).split())
    return {name.rstrip(".") for name in _NAMED.findall(prose)}


def _constants(source: str) -> dict[str, ast.expr]:
    return {
        node.targets[0].id: node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }


def _licence(source: str) -> str | None:
    value = _constants(source).get("license")
    return ast.literal_eval(value) if value is not None else None


def _sources() -> dict[str, str]:
    """The source of each template that builds from an inlined ``CONFIG``, by path."""
    texts = {str(p.relative_to(ZOO)): p.read_text(encoding="utf-8") for p in ZOO.rglob("*.py")}
    return {path: text for path, text in sorted(texts.items()) if "CONFIG" in _constants(text)}


def _declared(sources: dict[str, str]) -> dict[str, dict[str, str | None]]:
    """What each template naming a checkpoint declares, for every checkpoint that more
    than one names. None is a template that declares no licence."""
    declared: dict[str, dict[str, str | None]] = collections.defaultdict(dict)
    for path, text in sources.items():
        for name in _checkpoints(text):
            declared[name][path] = _licence(text)
    return {name: by for name, by in sorted(declared.items()) if len(by) > 1}


def _agree(by: dict[str, str | None]) -> bool:
    return len(set(by.values())) == 1


SHARED = _declared(_sources())


def test_every_config_names_its_checkpoint() -> None:
    sources = _sources()
    assert sources, "no template with an inlined CONFIG was found"
    unnamed = [path for path, text in sources.items() if not _checkpoints(text)]
    assert not unnamed, f"no checkpoint name found in: {unnamed}"
    assert SHARED, "no two templates name one checkpoint: nothing is compared"


def test_every_config_template_declares_a_licence() -> None:
    silent = [path for path, text in _sources().items() if not _licence(text)]
    assert not silent, f"no licence declared for the checkpoint of: {silent}"


@pytest.mark.parametrize("name", SHARED)
def test_one_checkpoint_has_one_licence(name: str) -> None:
    assert _agree(SHARED[name]), f"{name} is declared under more than one licence: {SHARED[name]}"


def test_no_offered_template_has_weights_barred_from_commercial_use() -> None:
    texts = {str(p.relative_to(ZOO)): p.read_text(encoding="utf-8") for p in ZOO.rglob("*.py")}
    barred = {path: lic for path, text in texts.items() if (lic := _licence(text)) in NON_COMMERCIAL}
    assert not barred, f"move to archive/, their weights bar commercial use: {barred}"


def test_every_barred_licence_is_one_an_archived_template_declares() -> None:
    archived = {_licence(p.read_text(encoding="utf-8")) for p in ARCHIVE.rglob("*.py")}
    assert NON_COMMERCIAL <= archived, f"misspelt or unused: {NON_COMMERCIAL - archived}"


def test_two_licences_for_one_checkpoint_are_found() -> None:
    doc = '"""Weights.\n\n(weights of\n``org/net-b16``).\n"""\n'
    comment = "# Architecture config for the vision tower of org/net-b16\n# (Net), inlined.\n"
    assert _checkpoints(doc) == _checkpoints(comment) == {"org/net-b16"}
    sources = {"a.py": doc + 'license = "MIT"\n', "b.py": comment + 'license = "Apache-2.0"\n'}
    declared = _declared(sources)
    assert declared == {"org/net-b16": {"a.py": "MIT", "b.py": "Apache-2.0"}}
    assert not _agree(declared["org/net-b16"])
    assert not _agree(_declared({**sources, "b.py": comment})["org/net-b16"])
    assert _agree(_declared({**sources, "b.py": comment + 'license = "MIT"\n'})["org/net-b16"])

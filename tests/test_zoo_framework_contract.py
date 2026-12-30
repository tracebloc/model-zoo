"""Every template's declared ``framework`` is one the PLATFORM stores.

``Experiment.framework`` is a Django ``CharField`` with choices, and it takes no
blank. A template declaring a value outside that set is refused when the
experiment is created, a 400 before the model file is looked at.

The accepted set is the backend's published ``enums.framework``, vendored as
``tests/contracts/tracebloc_backend/framework_choices.v1.json`` by
``tools/contract_copies.py`` and held to its pin by
``tests/test_contract_copies_held.py``. Nothing here restates a value.

Declarations are read by AST, module level only, so a ``framework`` key in a
config dict or a class attribute is out of reach by construction.
"""

from __future__ import annotations

import ast
import json
import pathlib
import re

import pytest
import test_model_contract as runner

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "model_zoo"
CONTRACT_PATH = ROOT / "tests" / "contracts" / "tracebloc_backend" / "framework_choices.v1.json"

_CONTRACT = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
ACCEPTED = frozenset(_CONTRACT["accepted_framework_values"])
BLANK_ACCEPTED = _CONTRACT["blank_is_accepted"]

#: A collapse detector for the walk, far below the real roster.
_MIN_TEMPLATES = 100


def _declared_framework(path: pathlib.Path) -> str | None:
    """The module-level ``framework`` string, or ``None`` for a support file.
    A declaration that is not a plain string literal fails: this file cannot
    say what it declares."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = None
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if not any(isinstance(t, ast.Name) and t.id == "framework" for t in targets):
            continue
        value = node.value
        assert isinstance(value, ast.Constant) and isinstance(value.value, str), (
            f"{path}: `framework` is not a plain string literal, so nothing can say what it declares"
        )
        found = value.value
    return found


def _storable(framework: str) -> bool:
    return framework in ACCEPTED or (framework == "" and BLANK_ACCEPTED)


DECLARED = {p: f for p in sorted(MODEL_ROOT.rglob("*.py")) if (f := _declared_framework(p)) is not None}


def test_the_zoo_roster_was_found() -> None:
    """Guard the guard: a walk that finds nothing passes as quietly as a clean
    one. A second reader, a regex, must find the same templates."""
    assert len(DECLARED) >= _MIN_TEMPLATES, (
        f"only {len(DECLARED)} file(s) under {MODEL_ROOT} declare `framework`, "
        f"below the {_MIN_TEMPLATES} collapse floor: the walk lost the tree"
    )
    pattern = re.compile(r'^framework\s*[:=][^=]', re.MULTILINE)
    by_regex = {p for p in MODEL_ROOT.rglob("*.py") if pattern.search(p.read_text(encoding="utf-8"))}
    assert by_regex == set(DECLARED), (
        f"the AST and regex readers disagree on which files declare `framework`: "
        f"{sorted(str(p.relative_to(ROOT)) for p in by_regex ^ set(DECLARED))}"
    )


def test_every_template_declares_a_framework_the_platform_stores() -> None:
    refused = sorted(
        f"{p.relative_to(ROOT)}: {f!r}" for p, f in DECLARED.items() if not _storable(f)
    )
    assert not refused, (
        f"these templates declare a framework the backend refuses (it stores "
        f"{sorted(ACCEPTED)}, blank {'allowed' if BLANK_ACCEPTED else 'refused'}), "
        f"so an experiment built from one gets a 400: {refused}"
    )


def test_every_framework_the_zoo_runs_is_one_the_platform_stores() -> None:
    """``test_model_contract.FRAMEWORK_IMPORT_NAME`` names the frameworks this
    repo's CI imports and runs. One the backend does not store would be tested
    here and refused there."""
    unstorable = sorted(set(runner.FRAMEWORK_IMPORT_NAME) - ACCEPTED)
    assert not unstorable, (
        f"test_model_contract.FRAMEWORK_IMPORT_NAME runs {unstorable}, which the "
        f"backend's published framework choices {sorted(ACCEPTED)} do not include"
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('framework = "pytorch"\n', "pytorch"),
        ('framework: str = "sklearn"\n', "sklearn"),
        ('CONFIG = {"framework": "x"}\n', None),
        ('class M:\n    framework = "x"\n', None),
        ('import os\n', None),
    ],
    ids=["assign", "annotated", "dict-key", "class-attribute", "none"],
)
def test_the_reader_sees_module_level_declarations_only(tmp_path, source, expected) -> None:
    path = tmp_path / "t.py"
    path.write_text(source, encoding="utf-8")
    assert _declared_framework(path) == expected


@pytest.mark.parametrize("source", ['framework = "py" + "torch"\n', "framework = FW\n", 'framework: str\n'])
def test_a_declaration_that_is_not_a_literal_fails(tmp_path, source) -> None:
    path = tmp_path / "t.py"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(AssertionError):
        _declared_framework(path)


@pytest.mark.parametrize(
    ("framework", "storable"),
    [("pytorch", True), ("torch", False), ("PyTorch", False), ("", BLANK_ACCEPTED)],
)
def test_the_rule_reads_the_published_set(framework, storable) -> None:
    """The verdict comes from the contract: a near miss is refused, and a blank
    follows the published ``blank_allowed``."""
    assert ("pytorch" in ACCEPTED) and _storable(framework) == storable

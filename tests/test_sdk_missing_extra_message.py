"""A template whose framework the user did not install says which SDK extra to install.

A user who runs ``pip install tracebloc`` with no extra and uploads a zoo template
gets the SDK's model check refusing it for a missing import. The refusal must end
with ``pip install 'tracebloc[<extra>]'``, and that extra must be one the SDK
declares whose requirements really ship the missing module: a bare
``ModuleNotFoundError``, or a hint naming the wrong extra, leaves the user stuck.

This runs the published SDK's own model check (``ModelChecker.model_func_checks``)
on every template's ``upload`` path from the index, in an environment holding the
SDK with NO extra. The SDK is the one ``.github/requirements/sdk.txt`` pins, and
only the ``bare-sdk`` job of ``published-sdk.yml`` installs it that way and sets
``MODEL_ZOO_SDK_BARE=1``. Without that variable this module skips; with it, a
missing SDK is a collection error, never a skip. Run it locally with::

    python -m venv .venv-bare && . .venv-bare/bin/activate
    pip install -r .github/requirements/test.txt tracebloc==<the version sdk.txt pins>
    MODEL_ZOO_SDK_BARE=1 pytest tests/test_sdk_missing_extra_message.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import shutil
from importlib import metadata
from unittest.mock import MagicMock

import pytest

if os.environ.get("MODEL_ZOO_SDK_BARE") != "1":
    pytest.skip(
        "runs in published-sdk.yml's bare-sdk job (MODEL_ZOO_SDK_BARE=1, the SDK "
        "from .github/requirements/sdk.txt installed with no extra)",
        allow_module_level=True,
    )

from tracebloc.validation.checker import ModelChecker  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "model_zoo"
ROWS = json.loads((MODEL_ROOT / "index.v1.json").read_text())["templates"]

#: The install line the SDK appends to a missing-import refusal, as it prints it.
HINT = re.compile(r"pip install 'tracebloc\[([A-Za-z0-9_.-]+)\]'")
MISSING = re.compile(r"No module named '([A-Za-z0-9_]+)")

#: Which PyPI distributions provide each module a template imports that only an SDK
#: extra ships. Written from PyPI's names, never from the SDK's metadata, so the
#: test can tell a hint naming the wrong extra from a right one. A template that
#: needs a module not listed here fails until the module is added.
MODULE_DISTS = {
    "catboost": ("catboost",),
    "interpret": ("interpret-core",),
    "lifelines": ("lifelines",),
    "lightgbm": ("lightgbm",),
    "sklearn": ("scikit-learn",),
    "sksurv": ("scikit-survival",),
    "timm": ("timm",),
    "torch": ("torch",),
    "torchvision": ("torchvision",),
    "transformers": ("transformers",),
    # The SDK picks the build by platform: `xgboost-cpu` on Linux.
    "xgboost": ("xgboost", "xgboost-cpu"),
}

#: A module no extra ships and no runner has, for the control template.
CONTROL_MODULE = "model_zoo_no_such_module"


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _declared_extras() -> dict[str, set[str]]:
    """``{extra: {distribution}}`` from the installed SDK's ``Requires-Dist``.
    Platform markers are ignored: the question is which extra declares a
    distribution at all."""
    extras: dict[str, set[str]] = {}
    for requirement in metadata.requires("tracebloc") or []:
        name = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
        extra = re.search(r"""\bextra\s*==\s*["']([^"']+)["']""", requirement)
        if name and extra:
            extras.setdefault(extra.group(1), set()).add(_normalize(name.group(1)))
    return extras


EXTRAS = _declared_extras()


def _model_check(source: pathlib.Path, tmp_path: pathlib.Path) -> tuple[bool, str]:
    """The SDK's model check on a copy of ``source``: the check writes beside the
    file it is given, and this checkout is not its to write into."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    copy = tmp_path / source.name
    shutil.copy2(source, copy)
    checker = ModelChecker(MagicMock(), model_name=copy.stem, model_path=str(copy))
    try:
        eligible, message, _name, _bar = checker.model_func_checks()
    except Exception as exc:  # a raise is a refusal too; keep its words
        return False, f"{type(exc).__name__}: {exc}"
    return bool(eligible), " ".join(str(message or "").split())


def test_the_environment_can_show_a_missing_extra() -> None:
    # Fails closed: no rows, an SDK declaring no extra, or a listed module that is
    # importable here would turn every case below into one that cannot go red.
    assert ROWS, "the index names no template"
    assert EXTRAS, "the installed SDK declares no extra in its metadata"
    importable = sorted(m for m in MODULE_DISTS if importlib.util.find_spec(m) is not None)
    assert not importable, f"installed here, so their missing extra cannot be shown: {importable}"


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["id"])
def test_the_refusal_names_an_extra_that_ships_the_missing_module(
    row: dict, tmp_path: pathlib.Path
) -> None:
    eligible, message = _model_check(MODEL_ROOT / row["upload"], tmp_path)
    assert not eligible, "the model check passed with no extra installed: it never imported the model"
    missing = MISSING.search(message)
    assert missing, f"refused, but not for a missing module: {message[-300:]}"
    module = missing.group(1)
    assert module in MODULE_DISTS, (
        f"the template needs `{module}`; add the distributions that provide it to MODULE_DISTS"
    )
    hint = HINT.search(message)
    assert hint, f"no `pip install 'tracebloc[...]'` line for `{module}`: {message[-300:]}"
    extra = hint.group(1)
    assert extra in EXTRAS, f"tracebloc[{extra}] is not an extra the SDK declares ({sorted(EXTRAS)})"
    wanted = {_normalize(d) for d in MODULE_DISTS[module]}
    assert wanted & EXTRAS[extra], (
        f"tracebloc[{extra}] requires {sorted(EXTRAS[extra])}, none of {sorted(wanted)}: "
        f"installing it would not provide `{module}`"
    )


def test_every_listed_module_is_one_a_template_needs(tmp_path: pathlib.Path) -> None:
    # MODULE_DISTS is written by hand, so an entry no template needs any more is a
    # claim nothing checks. The first import each template is refused for is enough
    # to reach every module the zoo stands on.
    needed = set()
    for row in ROWS:
        _eligible, message = _model_check(MODEL_ROOT / row["upload"], tmp_path / row["id"])
        found = MISSING.search(message)
        if found:
            needed.add(found.group(1))
    assert set(MODULE_DISTS) <= needed, f"no template is refused for {sorted(set(MODULE_DISTS) - needed)}"


def test_a_module_no_extra_ships_is_refused_without_a_hint(tmp_path: pathlib.Path) -> None:
    # The control: a hint printed for every missing module, or a refusal that never
    # reached the import, would pass the cases above without proving anything.
    source = tmp_path / "src" / "control.py"
    source.parent.mkdir()
    source.write_text(
        f"from {CONTROL_MODULE} import Model\n\n"
        'framework = "sklearn"\nmodel_type = ""\nmain_method = "MyModel"\n'
        'batch_size = 128\noutput_classes = 2\nnum_feature_points = 3\n'
        'category = "tabular_classification"\n\n\ndef MyModel():\n    return Model()\n'
    )
    eligible, message = _model_check(source, tmp_path)
    assert not eligible
    assert CONTROL_MODULE in message, message[-300:]
    assert not HINT.search(message), message[-300:]

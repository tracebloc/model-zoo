"""Every template uploads the way a user uploads it from a clone of this repo.

A user who clones the zoo passes one path to the SDK's ``upload_model``: a
one-file template's ``.py``, or a folder template's flat ``.zip``
(``tools/build_folder_zips.py``). ``model_zoo/index.v1.json`` names that file
per template as ``upload``. This runs the SDK's own local upload checks on it --
the code ``upload_model`` runs before its POST, with the network shut
(``tests/conftest.py``) -- so a template that a user cannot upload as cloned
goes red here instead of in their notebook. That is how the YOLO folders
shipped: ``yolo_v8/model.py`` uploaded alone fails with "loss.py file missing
in the zip", and nothing in this repo ran the SDK.

THE SDK IS PINNED in ``.github/requirements/sdk.txt`` (a released PyPI version,
installed beside the engine-pinned ``pytorch.txt``) and only the ``sdk-upload``
CI job installs it and sets ``MODEL_ZOO_SDK_UPLOAD=1``. Without that variable
this module skips as a whole, even where the SDK happens to be installed: the
full checks below are heavy, and ``make check`` must stay fast. With it, a
missing SDK is a collection error, never a skip: that job exists to look.
Run it locally with::

    pip install -r .github/requirements/sdk.txt
    MODEL_ZOO_SDK_UPLOAD=1 pytest tests/test_sdk_upload_from_clone.py

Three depths, by cost:

* every template: the SDK's ``get_paths`` resolves its ``upload`` path, with
  and without the extension, to that file (stdlib-cheap, every framework);
* every PyTorch template this job can build: the SDK's general model checks
  (``ModelChecker.model_func_checks``: extract or copy, parse, build), on a
  copy of the file in a temp directory, as ``upload_model`` makes them;
* every folder template, plus the smallest PyTorch template of each category:
  the whole local upload check, ``validate_model_file(upload=False)`` -- the
  task handler's checks and its training step on dummy data;
* every template of a category no other test trains (``TRAIN_FAMILIES``), plus
  the image templates ``test_template_any_width.py`` cannot rebuild: that same
  whole check, so each one takes a training step through the platform's own
  task handler. The SDK caps the smoke batch at 2 (since 7.1.16), so the
  heaviest (qwen2_5_0_5b) peaks near 10 GB. ci.yml's ``sdk-train`` job runs it
  in one shard per family, chosen by ``MODEL_ZOO_SDK_TRAIN_FAMILIES``.

And the reason the zips exist: a folder template's ``model.py`` uploaded on its
own is refused for its missing ``loss.py``, naming a zip this zoo ships.

And the docs' copy-and-rename rule for text models, on the smallest template of
each category that ships ``<stem>_tokenizer.json``: a renamed copy is refused
for its tokenizer until the tokenizer is copied and renamed with it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re
import shutil
from unittest.mock import MagicMock

import pytest

if os.environ.get("MODEL_ZOO_SDK_UPLOAD") != "1":
    pytest.skip(
        "runs in the sdk-upload CI job (MODEL_ZOO_SDK_UPLOAD=1, SDK from "
        ".github/requirements/sdk.txt)",
        allow_module_level=True,
    )

from tracebloc.user import User  # noqa: E402
from tracebloc.utils.data_probes import get_paths  # noqa: E402
from tracebloc.validation.checker import ModelChecker  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_index = _load("build_index", ROOT / "tools" / "build_index.py")
build_folder_zips = _load("build_folder_zips", ROOT / "tools" / "build_folder_zips.py")
# The RAM ceiling test_model_instantiates already skips on, read from there.
_TOO_LARGE_FOR_CI_RAM = _load(
    "model_contract_for_sdk", ROOT / "tests" / "test_model_contract.py"
)._TOO_LARGE_FOR_CI_RAM

MODEL_ROOT = build_index.MODEL_ROOT
ROWS = json.loads(build_index.INDEX_PATH.read_text())["templates"]
CONSTS = {
    str(path.relative_to(MODEL_ROOT).with_suffix("")): (path, consts)
    for path, consts in build_index.discover()
}
#: The templates the index leaves out: a clone still holds them, so they still upload.
UNLISTED_ROWS = [build_index.static_row(*CONSTS[id_]) for id_ in sorted(build_index.UNLISTED)]
FOLDERS = build_folder_zips.folders()


def _ids(row: dict) -> str:
    return row["id"]


def _pytorch_rows() -> list[dict]:
    return [r for r in ROWS if r["framework"] == "pytorch"]


def _unlisted_pytorch_rows() -> list[dict]:
    return [r for r in UNLISTED_ROWS if r["framework"] == "pytorch"]


def _full_check_rows() -> list[dict]:
    """Every folder template, and the smallest PyTorch template per category."""
    chosen = {r["id"]: r for r in _pytorch_rows() if r["upload"].endswith(".zip")}
    smallest: dict[str, dict] = {}
    for row in _pytorch_rows():
        best = smallest.get(row["category"])
        if best is None or (row["params"], row["id"]) < (best["params"], best["id"]):
            smallest[row["category"]] = row
    chosen.update({r["id"]: r for r in smallest.values()})
    return sorted(chosen.values(), key=_ids)


#: Categories no other test trains, by the sdk-train shard that trains every template
#: in them. The rest are trained elsewhere: tabular, image and time-series
#: classification, forecasting and time-to-event by test_template_any_width.py (and
#: forecasting again by test_forecasting_trainable.py), object detection by
#: test_od_torchvision_family_train_step.py and this file's folder-template rows.
TRAIN_FAMILIES = {
    "text": {
        "text_classification",
        "token_classification",
        "sentence_pair_classification",
        "multi_label_text_classification",
        "text_regression",
        "embeddings",
    },
    "language_model": {"masked_language_modeling", "causal_language_modeling", "seq2seq"},
    "vision": {"semantic_segmentation", "keypoint_detection"},
}
#: test_template_any_width.py trains every image template at a width other than its
#: own, except these: their width is pinned, so they train here, at their own.
_FIXED_WIDTH_IMAGE = {
    id_
    for id_ in _load("any_width_for_sdk", ROOT / "tests" / "test_template_any_width.py").FIXED_WIDTH
    if id_.startswith("image_classification/")
}
#: The templates test_template_train_step.py already trains, by id.
_TRAIN_STEP_IDS = {
    rel.removesuffix(".py")
    for rel in _load("train_step_for_sdk", ROOT / "tests" / "test_template_train_step.py").TORCH_CASES
}
TRAIN_FAMILIES_ENV = "MODEL_ZOO_SDK_TRAIN_FAMILIES"


def _family_of(row: dict) -> str | None:
    if row["id"] in _FIXED_WIDTH_IMAGE:
        return "vision"
    return next((f for f, cats in TRAIN_FAMILIES.items() if row["category"] in cats), None)


def _selected_families(raw: str | None) -> set[str]:
    """Unset: every family (a local run). Empty: none (the sdk-upload job)."""
    if raw is None:
        return set(TRAIN_FAMILIES)
    chosen = {f.strip() for f in raw.split(",") if f.strip()}
    unknown = chosen - set(TRAIN_FAMILIES)
    assert not unknown, f"{TRAIN_FAMILIES_ENV} names no family {sorted(unknown)}"
    return chosen


def _train_rows() -> list[dict]:
    """Every template of the selected families, but those already trained: by the
    full check above or by test_template_train_step.py."""
    families = _selected_families(os.environ.get(TRAIN_FAMILIES_ENV))
    already = {r["id"] for r in _full_check_rows()} | _TRAIN_STEP_IDS
    return sorted(
        (r for r in _pytorch_rows() if _family_of(r) in families and r["id"] not in already),
        key=_ids,
    )


def _clone_copy(row: dict, tmp_path: pathlib.Path) -> tuple[pathlib.Path, str | None]:
    """The upload file copied into ``tmp_path`` (the SDK extracts beside the
    file it is given, which must not be this checkout), and the tokenizer the
    template declares (``tokenizer_file``), copied beside it, as the README
    snippets pass it."""
    source = MODEL_ROOT / row["upload"]
    target = tmp_path / source.name
    shutil.copy2(source, target)
    _path, consts = CONSTS[row["id"]]
    tokenizer = consts.get("tokenizer_file")
    if isinstance(tokenizer, str):
        shutil.copy2(source.parent / tokenizer, tmp_path / tokenizer)
        return target, str(tmp_path / tokenizer)
    return target, None


def _skip_unbuildable(row: dict) -> None:
    if row["id"] + ".py" in _TOO_LARGE_FOR_CI_RAM:
        pytest.skip("random-init construction exceeds CI runner RAM")
    path, _consts = CONSTS[row["id"]]
    if not build_index.can_build(path, row["framework"]):
        pytest.skip(f"{row['framework']} or an optional library is not installed here")


def test_the_index_names_every_template_and_every_folder_zip() -> None:
    # Fails closed: an empty index or a rule that found no folder would make
    # every parametrized test below vanish while this module stayed green.
    assert ROWS
    assert sorted(r["id"] for r in ROWS + UNLISTED_ROWS) == sorted(CONSTS)
    zips = {r["upload"] for r in ROWS if r["upload"].endswith(".zip")}
    assert zips == {
        build_folder_zips.zip_path(f).relative_to(MODEL_ROOT).as_posix() for f in FOLDERS
    }
    assert zips, "no folder template in the index"


@pytest.mark.parametrize("row", ROWS + UNLISTED_ROWS, ids=_ids)
def test_the_sdk_resolves_the_upload_path(row: dict) -> None:
    upload = MODEL_ROOT / row["upload"]
    stem, suffix = upload.stem, upload.suffix
    for given in (str(upload), str(upload.with_suffix(""))):
        name, model_path, _weights, ext = get_paths(path=given)
        assert (name, model_path, ext) == (stem, str(upload), suffix), given


@pytest.mark.parametrize("row", _pytorch_rows() + _unlisted_pytorch_rows(), ids=_ids)
def test_the_sdk_general_checks_pass(row: dict, tmp_path: pathlib.Path) -> None:
    _skip_unbuildable(row)
    target, _tokenizer = _clone_copy(row, tmp_path)
    name, model_path, _weights, _ext = get_paths(path=str(target))
    checker = ModelChecker(MagicMock(), model_name=name, model_path=model_path)
    status, message, _name, _bar = checker.model_func_checks()
    assert status, message


def _validate(target: pathlib.Path, tokenizer: str | None):
    """``upload_model``'s checks, stopped before the POST."""
    handler = User._for_local_checks()._prepare_model_check(
        str(target.with_suffix("")), False, tokenizer
    )
    handler.validate_model_file(upload=False)
    return handler


@pytest.mark.parametrize("row", _full_check_rows(), ids=_ids)
def test_the_whole_local_upload_check_passes(row: dict, tmp_path: pathlib.Path) -> None:
    _skip_unbuildable(row)
    target, tokenizer = _clone_copy(row, tmp_path)
    handler = _validate(target, tokenizer)
    assert handler.validated, getattr(handler, "failure_reason", None)


@pytest.mark.parametrize("row", _train_rows(), ids=_ids)
def test_the_sdk_trains_every_template_of_its_family(row: dict, tmp_path: pathlib.Path) -> None:
    """The whole local check, so a training step through the platform's task handler,
    on every template of a category no other test trains (``TRAIN_FAMILIES``)."""
    test_the_whole_local_upload_check_passes(row, tmp_path)


def test_every_train_family_names_indexed_categories() -> None:
    """A renamed category would empty its family and the shard would pass on nothing;
    a family that took a category trained elsewhere would train it twice."""
    indexed = {r["category"] for r in _pytorch_rows()}
    for family, categories in TRAIN_FAMILIES.items():
        assert categories <= indexed, f"{family}: no such category {sorted(categories - indexed)}"
        assert {r["id"] for r in _pytorch_rows() if _family_of(r) == family}, family
    widths = _load("any_width_for_sdk", ROOT / "tests" / "test_template_any_width.py").WIDTHS
    claimed = set().union(*TRAIN_FAMILIES.values())
    assert not claimed & set(widths), "test_template_any_width.py already trains these"
    assert "object_detection" not in claimed
    assert _FIXED_WIDTH_IMAGE, "test_template_any_width.py pins no image template's width"


def test_the_family_selection_reads_unset_empty_and_named() -> None:
    assert _selected_families(None) == set(TRAIN_FAMILIES)
    assert _selected_families("") == set()
    assert _selected_families("text, vision") == {"text", "vision"}
    with pytest.raises(AssertionError, match="names no family"):
        _selected_families("txt")


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda f: f.relative_to(MODEL_ROOT).as_posix())
def test_a_folder_model_py_alone_is_refused_for_its_loss(
    folder: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    # Why the zips exist. A folder template's model.py passed on its own never
    # brings its loss.py, and the SDK refuses it -- so the README and the index
    # name the zip, and this goes red if that ever stops being true. The refusal
    # tells the user which zip to upload instead, so every zip it names must be a
    # folder template's zip in a clone of this repo.
    copy = tmp_path / folder.name
    shutil.copytree(folder, copy, ignore=shutil.ignore_patterns("__pycache__"))
    handler = _validate(copy / "model.py", None)
    reason = handler.failure_reason or ""
    assert not handler.validated
    assert "loss.py file missing" in reason, reason
    named = set(re.findall(r"model_zoo/[A-Za-z0-9_./-]+\.zip", reason))
    assert named, f"the refusal names no zip to upload instead: {reason}"
    shipped = {f"model_zoo/{r['upload']}" for r in ROWS if r["upload"].endswith(".zip")}
    shipped = {z for z in shipped if (ROOT / z).is_file()}
    assert named <= shipped, f"the refusal names {sorted(named - shipped)}, not a zip this zoo ships"


def _named_tokenizer_rows() -> list[dict]:
    """The smallest template of each category that ships ``<stem>_tokenizer.json``
    beside ``<stem>.py``: the file the SDK finds a text model's tokenizer by."""
    smallest: dict[str, dict] = {}
    for row in _pytorch_rows():
        upload = MODEL_ROOT / row["upload"]
        if upload.suffix != ".py" or not (upload.parent / f"{upload.stem}_tokenizer.json").is_file():
            continue
        best = smallest.get(row["category"])
        if best is None or (row["params"], row["id"]) < (best["params"], best["id"]):
            smallest[row["category"]] = row
    return sorted(smallest.values(), key=_ids)


def _renamed_copy(row: dict, tmp_path: pathlib.Path, *, with_tokenizer: bool) -> pathlib.Path:
    """What the docs tell a user to do to try another batch size: copy the
    template beside the original and its tokenizer, change ``batch_size`` in the
    copy, and (``with_tokenizer``) copy and rename the tokenizer to match."""
    source = MODEL_ROOT / row["upload"]
    tokenizer = source.parent / f"{source.stem}_tokenizer.json"
    shutil.copy2(source, tmp_path / source.name)
    shutil.copy2(tokenizer, tmp_path / tokenizer.name)
    text = source.read_text()
    batch = re.search(r"(?m)^batch_size\s*=\s*(\d+)\s*$", text)
    assert batch, f"{source.name} has no `batch_size = <n>` line to change"
    edited = text[: batch.start(1)] + ("2" if batch.group(1) == "4" else "4") + text[batch.end(1):]
    copy = tmp_path / f"{source.stem}_bs4.py"
    copy.write_text(edited)
    if with_tokenizer:
        shutil.copy2(tokenizer, tmp_path / f"{copy.stem}_tokenizer.json")
    return copy


def test_some_category_ships_a_named_tokenizer() -> None:
    # Fails closed: no row would make the two rename tests below vanish.
    assert _named_tokenizer_rows(), "no template ships a <stem>_tokenizer.json"


@pytest.mark.parametrize("row", _named_tokenizer_rows(), ids=_ids)
def test_a_renamed_text_template_without_its_tokenizer_is_refused_for_it(
    row: dict, tmp_path: pathlib.Path
) -> None:
    # The SDK finds the tokenizer by the model file's name, so a renamed copy
    # beside the original's tokenizer has none; the refusal must say a tokenizer
    # is what is missing. A causal language model's refusal names the
    # `<model>_tokenizer.json` rule the docs' copy-and-rename example follows.
    _skip_unbuildable(row)
    handler = _validate(_renamed_copy(row, tmp_path, with_tokenizer=False), None)
    reason = handler.failure_reason or ""
    assert not handler.validated, "a renamed copy with no tokenizer of its name passed"
    wanted = "_tokenizer.json" if row["category"] == "causal_language_modeling" else "tokenizer.json"
    assert wanted in reason, f"refused without naming {wanted}: {reason}"


@pytest.mark.parametrize("row", _named_tokenizer_rows(), ids=_ids)
def test_a_renamed_text_template_with_its_renamed_tokenizer_uploads(
    row: dict, tmp_path: pathlib.Path
) -> None:
    _skip_unbuildable(row)
    handler = _validate(_renamed_copy(row, tmp_path, with_tokenizer=True), None)
    assert handler.validated, handler.failure_reason

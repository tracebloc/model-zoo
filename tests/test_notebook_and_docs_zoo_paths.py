"""Every zoo path the quickstart notebook and the docs tell a user to use is in this zoo.

The training guide (``notebooks/traceblocTrainingGuide.ipynb`` on
tracebloc/quickstart ``main``) clones this repo and hands ``upload_model`` a path
in the clone; the docs at docs.tracebloc.io do the same. A template renamed,
moved or deleted here breaks those pages for every reader, so this holds them to
the tree:

* every zoo path a page hands ``upload_model`` (an ``upload_model(...)`` line or a
  ``MODEL_PATH = ...`` assignment, commented or not) is a file here, and a
  ``.zip`` is a folder template's ``upload`` in the index; the notebook's paths
  start with the directory its own ``git clone`` writes to;
* each page tells a reader to upload at least one folder template's zip, since
  a folder's ``model.py`` uploaded alone is refused for its missing ``loss.py``
  (``tests/test_sdk_upload_from_clone.py``);
* every other zoo file the notebook names is a file here, and every row of its
  task table names a ``model_zoo/<task>/<framework>/`` that holds a model, in a
  framework the published SDK's ``Framework`` enum takes, spelled the same in
  the row's ``Framework`` cell and its path;
* the docs' copy-and-rename example for a text model renames a template that
  ships ``<stem>_tokenizer.json`` here (the SDK side of that rule:
  ``test_a_renamed_text_template_*`` in ``tests/test_sdk_upload_from_clone.py``).

The pages are fetched by ``published-sdk.yml``'s ``bare-sdk`` job, which sets
``MODEL_ZOO_CONSUMERS=1``, ``MODEL_ZOO_QUICKSTART`` (a checkout) and
``MODEL_ZOO_DOCS`` (the site's ``llms-full.txt``: every page as served). Without
``MODEL_ZOO_CONSUMERS`` this module skips; with it, a page that cannot be read is
a failure, never a skip.
"""

from __future__ import annotations

import json
import os
import pathlib
import re

import pytest

if os.environ.get("MODEL_ZOO_CONSUMERS") != "1":
    pytest.skip(
        "runs in published-sdk.yml's bare-sdk job (MODEL_ZOO_CONSUMERS=1 with the "
        "quickstart checkout and the docs fetched)",
        allow_module_level=True,
    )

from tracebloc.utils.constants import Framework  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "model_zoo"
ZOO = "model_zoo/"
UPLOADS = {r["upload"] for r in json.loads((MODEL_ROOT / "index.v1.json").read_text())["templates"]}
FOLDER_ZIPS = {u for u in UPLOADS if u.endswith(".zip")}
NOTEBOOK = pathlib.Path(os.environ.get("MODEL_ZOO_QUICKSTART", "")) / "notebooks" / "traceblocTrainingGuide.ipynb"
DOCS = pathlib.Path(os.environ.get("MODEL_ZOO_DOCS", ""))

#: A quoted zoo path ending in `.py` or `.zip`; `<task>`-style placeholders hold
#: `<`, which is outside the class, so they never match.
_QUOTED = re.compile(r"""["']([^"'\s<>]*?model_zoo/[A-Za-z0-9_./-]+\.(?:py|zip))["']""")
_UPLOAD_LINE = re.compile(r"upload_model\s*\(|\bMODEL_PATH\s*=")
_CLONE = re.compile(r"git clone\s+\S*tracebloc/model-zoo(?:\.git)?\s+(\S+)")
_NAMED = re.compile(r"model_zoo/[A-Za-z0-9_][A-Za-z0-9_./-]*?\.(?:py|zip)\b")
_TABLE_DIR = re.compile(r"model_zoo/([A-Za-z0-9_]+)/([A-Za-z0-9_]+)/?`")
_RENAME = re.compile(
    r"`([A-Za-z0-9_]+)\.py`\s+and\s+`([A-Za-z0-9_]+)_tokenizer\.json`\s+become\s+"
    r"`([A-Za-z0-9_]+)\.py`\s+and\s+`([A-Za-z0-9_]+)_tokenizer\.json`"
)
#: The table's display names that are not the SDK's value, keyed by `_token(name)`.
_SPELLINGS = {"scikitlearn": "sklearn"}


def _token(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _rel(written: str) -> str:
    """``../model-zoo/model_zoo/a/b.zip`` -> ``a/b.zip``."""
    return written[written.index(ZOO) + len(ZOO):]


def _upload_paths(text: str) -> list[str]:
    return list(dict.fromkeys(
        m.group(1) for line in text.splitlines() if _UPLOAD_LINE.search(line)
        for m in _QUOTED.finditer(line)
    ))


def _notebook() -> tuple[str, str]:
    """``(code cells, every cell)`` of the training guide."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    source = [(c["cell_type"], "".join(c["source"]) if isinstance(c["source"], list) else c["source"])
              for c in cells]
    return "\n".join(s for kind, s in source if kind == "code"), "\n".join(s for _k, s in source)


def _docs() -> str:
    return DOCS.read_text(encoding="utf-8")


def _path_problems(written: str) -> list[str]:
    rel = _rel(written)
    if not (MODEL_ROOT / rel).is_file():
        return [f"`{written}` names {ZOO}{rel}, which this zoo does not have"]
    if rel.endswith(".zip") and rel not in FOLDER_ZIPS:
        return [f"`{written}` is a zip the index names as no template's `upload`"]
    return []


def _table_rows(text: str) -> list[tuple[str, str, str]]:
    """``(Framework cell, task, framework segment)`` for each row of a markdown
    table with a ``Framework`` column whose cells name ``model_zoo/<task>/<fw>/``."""
    rows, column = [], None
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            column = None
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if column is None:
            lowered = [c.lower() for c in cells]
            column = lowered.index("framework") if "framework" in lowered else None
            continue
        for cell in cells:
            found = _TABLE_DIR.search(cell)
            if found and column < len(cells):
                rows.append((cells[column], found.group(1), found.group(2)))
                break
    return rows


def test_the_pages_are_read() -> None:
    assert NOTEBOOK.is_file(), f"no training guide at {NOTEBOOK} (MODEL_ZOO_QUICKSTART)"
    assert DOCS.is_file() and DOCS.stat().st_size, f"no docs text at {DOCS} (MODEL_ZOO_DOCS)"
    assert FOLDER_ZIPS, "the index names no folder template's zip"


def test_the_notebook_uploads_paths_its_clone_has() -> None:
    code, every = _notebook()
    clone = _CLONE.search(code)
    assert clone, "the notebook no longer clones tracebloc/model-zoo"
    prefix = clone.group(1).rstrip("/") + "/"
    paths = _upload_paths(every)
    assert {_rel(p) for p in paths} & FOLDER_ZIPS, (
        f"the notebook uploads no folder template's zip ({sorted(FOLDER_ZIPS)})"
    )
    problems = [f"`{p}` is not under `{prefix}`, where the notebook clones the zoo"
                for p in paths if not p.startswith(prefix)]
    problems += [problem for p in paths for problem in _path_problems(p)]
    assert not problems, "\n".join(problems)


def test_every_zoo_file_the_notebook_names_exists() -> None:
    _code, every = _notebook()
    named = {_rel(m.group(0)) for m in _NAMED.finditer(every)}
    assert named, "the notebook names no zoo file"
    assert not sorted(n for n in named if not (MODEL_ROOT / n).is_file()), named


def test_every_task_table_row_names_a_zoo_directory_in_a_framework_the_sdk_takes() -> None:
    _code, every = _notebook()
    rows = _table_rows(every)
    assert rows, f"the notebook has no task table naming {ZOO}<task>/<framework>/"
    taken = {_token(f.value) for f in Framework}
    problems = []
    for cell, task, segment in rows:
        directory = MODEL_ROOT / task / segment
        holds = directory.is_dir() and any(
            (p.is_file() and p.suffix in (".py", ".zip")) or (p / "model.py").is_file()
            for p in directory.iterdir()
        )
        if not holds:
            problems.append(f"{ZOO}{task}/{segment}/ holds no model in this zoo")
        said = _SPELLINGS.get(_token(cell), _token(cell))
        if said not in taken or _token(segment) not in taken:
            problems.append(f"{task}: `{cell}` / `{segment}/` is not a framework the SDK takes {sorted(taken)}")
        elif said != _token(segment):
            problems.append(f"{task}: the row says `{cell}` but its path is `{segment}/`")
    assert not problems, "\n".join(problems)


def test_the_docs_upload_paths_this_zoo_has() -> None:
    paths = _upload_paths(_docs())
    assert {_rel(p) for p in paths} & FOLDER_ZIPS, (
        f"the docs upload no folder template's zip ({sorted(FOLDER_ZIPS)})"
    )
    problems = [problem for p in paths for problem in _path_problems(p)]
    assert not problems, "\n".join(problems)


def test_the_docs_rename_example_is_a_template_that_ships_its_tokenizer() -> None:
    examples = {m.groups() for m in _RENAME.finditer(_docs())}
    assert examples, "the docs no longer show renaming a model file with its `_tokenizer.json`"
    problems = []
    for old, old_tokenizer, new, new_tokenizer in sorted(examples):
        if old != old_tokenizer or new != new_tokenizer or old == new:
            problems.append(f"the example pairs `{old}.py`/`{old_tokenizer}_tokenizer.json` with "
                            f"`{new}.py`/`{new_tokenizer}_tokenizer.json`: not one file renamed")
        elif not any((p.parent / f"{old}_tokenizer.json").is_file()
                     for p in MODEL_ROOT.glob(f"*/*/{old}.py")):
            problems.append(f"the example renames `{old}.py`, which this zoo does not ship "
                            f"with a `{old}_tokenizer.json` beside it")
    assert not problems, "\n".join(problems)

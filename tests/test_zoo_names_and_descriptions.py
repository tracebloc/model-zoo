"""A ready-made model's shown name, its description and its size agree.

A user picks a model by the label in ``model_zoo/index.v1.json`` and reads about it
in the template's docstring and its task's README. Four rules hold these together:

* a model with a hand-written name (``LABEL_NAMES`` in ``tools/build_index.py``)
  has it as its label, opens its docstring with it, and carries it on every README
  line that links the file;
* a README links listed models only;
* a parameter count written in a docstring's first paragraph or a README's Params
  column is within ``TOLERANCE`` of the count in the index;
* no two listed models of one task build the same network from the same ``CONFIG``,
  except the pairs in ``SAME_NETWORK``, which start from different weights.

Standard library only, so it runs in every CI framework job.
"""

from __future__ import annotations

import ast
import collections
import importlib.util
import json
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_index", ROOT / "tools" / "build_index.py")
build_index = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_index)

ZOO = build_index.MODEL_ROOT
ROWS = {row["id"]: row for row in json.loads(build_index.INDEX_PATH.read_text())["templates"]}
TREES = {id_: ast.parse((ZOO / f"{id_}.py").read_text(encoding="utf-8")) for id_ in ROWS}
DOCS = {id_: ast.get_docstring(tree) or "" for id_, tree in TREES.items()}
READMES = {path.parent.name: path.read_text(encoding="utf-8") for path in ZOO.glob("*/README.md")}

#: How far a rounded or commonly quoted size may be from the real count.
TOLERANCE = 0.10

#: Models whose written size is not the index's. Remove a row when its text is fixed.
OTHER_SIZE = {
    # The size of the backbone alone, and the text says so.
    "object_detection/pytorch/faster_rcnn_swin_t",
    "object_detection/pytorch/fcos_swin_t",
    # The text is wrong.
    "image_classification/pytorch/squeezenet",
    "masked_language_modeling/pytorch/conv_mlm",
    "masked_language_modeling/pytorch/deep_narrow_mlm",
    "masked_language_modeling/pytorch/medium_mlm",
    "masked_language_modeling/pytorch/simple_mlm",
    "masked_language_modeling/pytorch/tiny_mlm",
    "masked_language_modeling/pytorch/wide_mini_mlm",
}

#: Models of one task that build one network and differ in the weights they start from.
SAME_NETWORK = {
    ("text_classification/pytorch/bert_base_uncased",
     "text_classification/pytorch/bert_base_uncased_scratch"),
    ("text_classification/pytorch/distilbert", "text_classification/pytorch/distilbert_scratch"),
    ("text_classification/pytorch/gte_modernbert", "text_classification/pytorch/modernbert"),
}

_UNIT = {"K": 1e3, "M": 1e6, "B": 1e9}
_SIZE = r"(\d+(?:\.\d+)?)\s?([KMB])"
_DOC_SIZE = re.compile(_SIZE + r"[ -](?:params?|parameters)\b")
_CELL_SIZE = re.compile(r"\|\s*~?" + _SIZE + r"\s*(?=\|)")
_LINK = re.compile(r"\]\(([\w./-]+)\.py\)")


def _plain(text: str) -> str:
    """``text`` as a name is compared: "Qwen2.5-0.5B" is "Qwen2.5 0.5B"."""
    return re.sub(r"[\s-]+", " ", text).lower()


def _opens_with(doc: str, name: str) -> bool:
    return re.match(re.escape(_plain(name)) + r"(?![\w.])", _plain(doc)) is not None


def _links(readmes: dict[str, str]) -> list[tuple[str, str]]:
    """Every (template id, line) pair of a README line that links a template."""
    return [
        (f"{task}/{stem}", line)
        for task, text in sorted(readmes.items())
        for line in text.splitlines()
        for stem in sorted(set(_LINK.findall(line)))
    ]


def _named() -> dict[str, str]:
    """The hand-written name of each listed model that has one, by id."""
    names = {id_: build_index.template_name(pathlib.PurePosixPath(f"{id_}.py")) for id_ in ROWS}
    return {
        id_: build_index.LABEL_NAMES[name]
        for id_, name in names.items()
        if name in build_index.LABEL_NAMES
    }


def _unnamed_links(readmes: dict[str, str], named: dict[str, str]) -> list[str]:
    return [
        f"{id_}: {line}"
        for id_, line in _links(readmes)
        if id_ in named and _plain(named[id_]) not in _plain(line)
    ]


def _unlisted_links(readmes: dict[str, str]) -> list[str]:
    return [f"{id_}: {line}" for id_, line in _links(readmes) if id_ not in ROWS]


def _wrong_sizes(docs: dict[str, str], readmes: dict[str, str]) -> dict[str, list[str]]:
    """Each written size that is more than ``TOLERANCE`` off the index, by id."""
    claims = [(id_, _DOC_SIZE.findall(doc.split("\n\n")[0])) for id_, doc in docs.items()]
    claims += [(id_, _CELL_SIZE.findall(line)) for id_, line in _links(readmes)]
    wrong = collections.defaultdict(list)
    for id_, sizes in claims:
        for number, unit in sizes:
            real = ROWS[id_]["params"] if id_ in ROWS else None
            if real is None or abs(float(number) * _UNIT[unit] / real - 1) > TOLERANCE:
                wrong[id_].append(f"{number}{unit}, the index says {real}")
    return dict(wrong)


def _config(tree: ast.Module) -> str | None:
    """The module-level ``CONFIG`` a template builds its network from, if it has one."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "CONFIG":
            return ast.unparse(node.value)
    return None


def _same_network(trees: dict[str, ast.Module]) -> set[tuple[str, ...]]:
    groups = collections.defaultdict(list)
    for id_, tree in trees.items():
        if config := _config(tree):
            groups[id_.split("/")[0], config].append(id_)
    return {tuple(sorted(ids)) for ids in groups.values() if len(ids) > 1}


def test_every_hand_written_name_belongs_to_a_listed_model() -> None:
    assert set(_named().values()) == set(build_index.LABEL_NAMES.values())


def test_the_label_and_the_docstring_carry_the_hand_written_name() -> None:
    named = _named()
    assert {id_: ROWS[id_]["label"] for id_ in named} == named
    wrong = [f"{id_}: {name!r}" for id_, name in named.items() if not _opens_with(DOCS[id_], name)]
    assert not wrong, "docstrings that do not open with the shown name:\n" + "\n".join(wrong)


def test_a_readme_line_names_the_model_as_shown() -> None:
    assert len(_links(READMES)) > 100  # the link pattern still finds the tables
    wrong = _unnamed_links(READMES, _named())
    assert not wrong, "README lines without the shown name:\n" + "\n".join(wrong)


def test_a_readme_links_listed_models_only() -> None:
    wrong = _unlisted_links(READMES)
    assert not wrong, "README links to a model that is not in the index:\n" + "\n".join(wrong)


def test_a_written_size_is_the_models_size() -> None:
    wrong = _wrong_sizes(DOCS, READMES)
    new = {id_: found for id_, found in wrong.items() if id_ not in OTHER_SIZE}
    assert not new, f"written sizes that are not the model's: {new}"
    assert OTHER_SIZE <= wrong.keys(), f"fixed, remove: {sorted(OTHER_SIZE - wrong.keys())}"


def test_no_network_is_listed_under_two_names() -> None:
    assert _same_network(TREES) == SAME_NETWORK


LENET = "image_classification/pytorch/lenet"


@pytest.mark.parametrize(
    "doc", ["LeNet-5 (LeCun, 1998).", "A LeNet style CNN.", "LeNet style CNNs", ""]
)
def test_a_docstring_with_another_name_is_found(doc: str) -> None:
    assert not _opens_with(doc, "LeNet style CNN")


def test_a_docstring_may_hyphenate_the_name() -> None:
    assert _opens_with("Qwen2.5-0.5B (Alibaba, 2024)", "Qwen2.5 0.5B")
    assert _opens_with("ViT-MAE Base (pose): a backbone", "ViT-MAE Base (pose)")


def test_a_readme_line_with_another_name_is_found() -> None:
    row = "| [`lenet.py`](pytorch/lenet.py) | 1998 baseline |"
    assert _unnamed_links({"image_classification": row}, _named()) == [f"{LENET}: {row}"]


def test_a_readme_link_to_an_unlisted_model_is_found() -> None:
    row = "| [`segmenter.py`](pytorch/segmenter.py) | Pure transformer |"
    assert _unlisted_links({"semantic_segmentation": row})


@pytest.mark.parametrize("size", ["60K", "4.8M", "6 M", "5.4B"])
def test_a_wrong_size_is_found(size: str) -> None:
    assert LENET in _wrong_sizes({LENET: f"A CNN (~{size} params)."}, {})
    row = f"| [`lenet.py`](pytorch/lenet.py) | ~{size} | teaching |"
    assert LENET in _wrong_sizes({}, {"image_classification": row})


def test_a_rounded_size_passes() -> None:
    assert not _wrong_sizes({LENET: "A CNN, ~5.4M params.\n\nThe first had 60K params."}, {})


def test_one_model_under_two_names_is_found() -> None:
    pair = tuple(f"semantic_segmentation/pytorch/{name}" for name in ("segformer", "segmenter"))
    trees = {id_: ast.parse((ZOO / f"{id_}.py").read_text(encoding="utf-8")) for id_ in pair}
    assert _same_network(trees) == {pair}

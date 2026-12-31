# mutates: tools/seed_index.py
"""Mutation rows for ``tools/seed_index.py``.

``resolve`` picks the one template a dump directory belongs to, and every seed tool
trusts its answer. Each row starts from a copy of the REAL PyTorch templates, on which
the name resolves, makes one change, and asserts the refusal by its text.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import re
import shutil

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Named by its repo-relative path: the mutation-coverage gate reads the literal path.
TOOL = "tools/seed_index.py"
CONTRACT = "tests/test_model_contract.py"


def _load():
    spec = importlib.util.spec_from_file_location("seed_index_rows_tool", ROOT / TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tool = _load()


@pytest.fixture
def zoo(tmp_path):
    """The real PyTorch templates, and the file that lists the ones too big to build."""
    for path in (ROOT / "model_zoo").glob("*/pytorch/*.py"):
        copy = tmp_path / path.relative_to(ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, copy)
    (tmp_path / "tests").mkdir()
    shutil.copy(ROOT / CONTRACT, tmp_path / CONTRACT)
    return tmp_path


def template(zoo, category, stem):
    return zoo / "model_zoo" / category / "pytorch" / f"{stem}.py"


def resolve(zoo, dump_dir, recorded=None):
    return tool.resolve(tool.build_index(zoo), dump_dir, recorded)


def assert_resolves(zoo, dump_dir, category, stem, recorded=None):
    assert resolve(zoo, dump_dir, recorded) == (category, template(zoo, category, stem))


def assert_refused(zoo, dump_dir, error, recorded=None):
    with pytest.raises(tool.AmbiguousTemplate, match=f"^{re.escape(error)}"):
        resolve(zoo, dump_dir, recorded)


def test_the_real_zoo_resolves_every_dump_name(zoo):
    """The known-good state: each template that names a hosted dump is found by its name."""
    names = {category: prefix for prefix, category in tool.DUMP_DIR_CATEGORY_PREFIXES.items()}
    index = tool.build_index(zoo)
    hosted = [
        (stem, category, path)
        for stem, found in index.items()
        for category, path in found
        if f"{stem}_weights.pkl" in path.read_text(encoding="utf-8")
    ]
    assert hosted
    stems = [stem for stem, _, _ in hosted]
    for stem, category, path in hosted:
        name = names.get(category, "") + stem if stems.count(stem) > 1 else stem
        assert resolve(zoo, name) == (category, path)


def test_row_a_dump_with_no_template_is_named(zoo):
    assert_resolves(zoo, "segformer", "semantic_segmentation", "segformer")
    template(zoo, "semantic_segmentation", "segformer").unlink()
    assert not template(zoo, "semantic_segmentation", "segformer").exists()
    assert_refused(zoo, "segformer", "segformer: no template named segformer.py in the zoo")


def test_row_a_stem_two_categories_share_is_refused_not_picked(zoo):
    assert_resolves(zoo, "segformer", "semantic_segmentation", "segformer")
    twin = template(zoo, "image_classification", "segformer")
    shutil.copy(template(zoo, "semantic_segmentation", "segformer"), twin)
    assert twin.is_file()
    assert_refused(
        zoo,
        "segformer",
        "segformer: segformer.py exists in ['image_classification', 'semantic_segmentation'] "
        "and the dump directory names no category. Add a DUMP_DIR_CATEGORY_PREFIXES entry",
    )
    # What the dump records about itself settles it.
    assert_resolves(
        zoo, "segformer", "image_classification", "segformer", recorded="image_classification"
    )


def test_row_a_bare_name_whose_owner_is_gone_does_not_fall_to_the_other(zoo):
    assert_resolves(zoo, "bert_base_uncased", "text_classification", "bert_base_uncased")
    template(zoo, "text_classification", "bert_base_uncased").unlink()
    assert not template(zoo, "text_classification", "bert_base_uncased").exists()
    assert_refused(
        zoo,
        "bert_base_uncased",
        "bert_base_uncased: names category text_classification, but bert_base_uncased.py "
        "exists only in ['sentence_pair_classification']",
    )


def test_row_a_prefixed_name_whose_template_is_gone_does_not_fall_to_the_other(zoo):
    dump = "text_regression_esm2_35m"
    assert_resolves(zoo, dump, "text_regression", "esm2_35m")
    template(zoo, "text_regression", "esm2_35m").unlink()
    assert not template(zoo, "text_regression", "esm2_35m").exists()
    assert_refused(
        zoo,
        dump,
        f"{dump}: names category text_regression, but esm2_35m.py exists only in "
        "['multi_label_text_classification']",
    )


def test_row_a_recorded_category_that_contradicts_the_name_is_refused(zoo):
    right, wrong = "text_classification", "sentence_pair_classification"
    assert_resolves(zoo, "bert_base_uncased", right, "bert_base_uncased", recorded=right)
    assert_refused(
        zoo,
        "bert_base_uncased",
        f"bert_base_uncased: records category {wrong}, but its name files it under {right}. "
        "Two claims disagree; refusing to pick one",
        recorded=wrong,
    )


@pytest.mark.parametrize("recorded", ["", 3], ids=["empty", "number"])
def test_row_a_recorded_category_that_is_no_name_is_refused(zoo, recorded):
    good = "semantic_segmentation"
    assert_resolves(zoo, "segformer", good, "segformer", recorded=good)
    assert_refused(
        zoo,
        "segformer",
        f"segformer: records category {recorded!r}, which is not a category name",
        recorded=recorded,
    )


def test_row_a_declaration_turned_into_a_comment_declares_nothing(zoo):
    """``read_prefixes`` decides which keys a seed leaves out."""
    path = template(zoo, "semantic_segmentation", "segformer")
    prefixes = tool.read_prefixes(path)
    assert prefixes and all(isinstance(p, str) for p in prefixes)
    text = path.read_text(encoding="utf-8")
    assert text.count(f"\n{tool.CONSTANT} = ") == 1
    path.write_text(text.replace(f"\n{tool.CONSTANT} = ", f"\n# {tool.CONSTANT} = "))
    assert f"# {tool.CONSTANT} = " in path.read_text(encoding="utf-8")
    assert tool.read_prefixes(path) is None


def test_row_a_template_too_big_for_ci_is_read_from_the_contract_test(zoo):
    entry = "semantic_segmentation/pytorch/segformer.py"
    path = zoo / CONTRACT
    text = path.read_text(encoding="utf-8")
    (listed,) = [
        node
        for node in ast.parse(text).body
        if isinstance(node, ast.Assign) and node.targets[0].id == "_TOO_LARGE_FOR_CI_RAM"
    ]
    assert entry not in tool.ci_ram_skips(zoo)
    lines = text.splitlines(keepends=True)
    lines[listed.lineno - 1 : listed.end_lineno] = [f'_TOO_LARGE_FOR_CI_RAM = {{"{entry}"}}\n']
    path.write_text("".join(lines), encoding="utf-8")
    assert tool.ci_ram_skips(zoo) == {entry}

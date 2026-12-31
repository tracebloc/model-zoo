# mutates: tools/check_dump_coverage.py
"""Mutation rows for ``tools/check_dump_coverage.py``.

Each row starts from the REAL PyTorch templates and a manifest that names one dump for
each template that expects one, asserts the tool passes, makes one change, asserts it
applied, and asserts the exact lines the tool reports.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import shutil
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Named by its repo-relative path: the mutation-coverage gate reads the literal path.
TOOL = "tools/check_dump_coverage.py"

SEGFORMER = "semantic_segmentation/segformer"
VIT = "image_classification/vit"
FINDINGS = ("WARNING", "BAD STATUS", "UNCLASSIFIED", "AMBIGUOUS", "NO DUMP", "ORPHAN DUMP",
            "RETIRED ", "FAIL ", "--", "no migrated")
COUNT = re.compile(r".* : \d+")


@pytest.fixture(scope="module")
def tool():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("check_dump_coverage_rows_tool", ROOT / TOOL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "tools"))
    return module


class Zoo:
    """The copy, its manifest, and the tool run on both."""

    def __init__(self, tool, root, capsys):
        self.tool, self.root, self.capsys = tool, root, capsys
        self.manifest = root / "manifest.json"

    def template(self, key):
        category, stem = key.split("/")
        return self.root / "model_zoo" / category / "pytorch" / f"{stem}.py"

    def entries(self):
        return json.loads(self.manifest.read_text())["entries"]

    def write(self, entries):
        self.manifest.write_text(json.dumps({"entries": entries}))
        assert self.entries() == entries

    def run(self, *args):
        """The exit status and the finding lines, without their leading spaces."""
        self.capsys.readouterr()
        status = self.tool.main(["--zoo", str(self.root), *map(str, args)])
        lines = [line.strip() for line in self.capsys.readouterr().out.splitlines()]
        return status, [x for x in lines if x.startswith(FINDINGS) and not COUNT.fullmatch(x)]

    def check(self):
        return self.run("--manifest", self.manifest)

    def rewrite(self, key, old, new):
        path = self.template(key)
        text = path.read_text(encoding="utf-8")
        assert old in text
        path.write_text(text.replace(old, new), encoding="utf-8")
        assert old not in path.read_text(encoding="utf-8")


@pytest.fixture
def zoo(tool, tmp_path, capsys):
    for path in (ROOT / "model_zoo").glob("*/pytorch/*.py"):
        copy = tmp_path / path.relative_to(ROOT)
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, copy)
    zoo = Zoo(tool, tmp_path, capsys)
    expecting = [r for r in tool.survey(tmp_path).values() if r["status"] == tool.EXPECTS_SEED]
    names = [record["candidates"][0] for record in expecting]
    assert len(names) == len(set(names)) > 0
    zoo.write({name: {"file": f"{name}_weights.pkl"} for name in names})
    assert zoo.check() == (0, [])
    return zoo


@pytest.mark.parametrize(
    ("dump", "key"),
    [
        ("segformer", SEGFORMER),
        # A shared stem: the other category's dump must not stand in for this one.
        ("sentence_pair_bert_base_uncased", "sentence_pair_classification/bert_base_uncased"),
        ("bert_base_uncased", "text_classification/bert_base_uncased"),
    ],
)
def test_row_a_template_whose_dump_is_not_in_the_manifest_is_named(zoo, dump, key):
    entries = zoo.entries()
    del entries[dump]
    zoo.write(entries)
    assert zoo.check() == (1, [f"NO DUMP       {key}: looked for ['{dump}']"])


def test_row_a_staged_folder_that_is_gone_is_named(zoo):
    staged = zoo.root / "staged"
    for name in zoo.entries():
        (staged / name).mkdir(parents=True)
    assert zoo.run("--dumps-dir", staged) == (0, [])
    (staged / "segformer").rmdir()
    assert not (staged / "segformer").exists()
    assert zoo.run("--dumps-dir", staged) == (
        1, [f"NO DUMP       {SEGFORMER}: looked for ['segformer']"]
    )


def test_row_a_deleted_template_leaves_its_dump_an_orphan(zoo):
    zoo.template(SEGFORMER).unlink()
    assert not zoo.template(SEGFORMER).exists()
    orphan = "ORPHAN DUMP   segformer: no seed-expecting template claims it"
    assert zoo.check() == (1, [orphan])


def test_row_a_retirement_with_a_misspelt_status_is_named(zoo):
    zoo.template(SEGFORMER).unlink()
    entries = zoo.entries()
    entries["segformer"]["status"] = "retired"
    zoo.write(entries)
    kept = "RETIRED DUMP  segformer: no template claims it, and the manifest says so on purpose"
    status, findings = zoo.check()
    assert status == 0 and [f.split(" —")[0] for f in findings] == [kept]
    entries["segformer"]["status"] = "retried"
    zoo.write(entries)
    status, findings = zoo.check()
    assert status == 1
    assert [f.split(". ")[0] for f in findings] == [
        "BAD STATUS    segformer: 'retried': not one of ['retired']",
        "ORPHAN DUMP   segformer: no seed-expecting template claims it",
    ]


def test_row_an_unknown_status_alone_is_red(zoo):
    entries = zoo.entries()
    entries["segformer"]["status"] = "live"
    zoo.write(entries)
    status, findings = zoo.check()
    assert status == 1
    assert [f.split(". ")[0] for f in findings] == [
        "BAD STATUS    segformer: 'live': not one of ['retired']"
    ]


def test_row_a_retired_dump_a_template_still_claims_is_named(zoo):
    entries = zoo.entries()
    entries["segformer"]["status"] = "retired"
    zoo.write(entries)
    assert zoo.check() == (
        1,
        [
            "RETIRED IN USE segformer: the manifest retires this dump, but a seed-expecting "
            "template claims it. Either the retirement is stale or the template should not "
            "have come back"
        ],
    )


def test_row_a_docstring_that_no_longer_names_the_dump_is_unclassified(zoo):
    zoo.rewrite(SEGFORMER, "segformer_weights.pkl", "the weights file")
    entries = zoo.entries()
    del entries["segformer"]
    zoo.write(entries)
    assert zoo.check() == (
        1,
        [
            f"UNCLASSIFIED  {SEGFORMER}: migrated, but says nothing about whether it needs a "
            "hosted seed. Either name its segformer_weights.pkl in the docstring, or state "
            "that it random-initialises by design and uploads with weights=False"
        ],
    )


def test_row_a_template_that_says_both_is_unclassified(zoo):
    zoo.rewrite(VIT, "there is no weight file:", "there is no weight file (vit_weights.pkl):")
    assert zoo.check() == (
        1,
        [
            f"UNCLASSIFIED  {VIT}: names vit_weights.pkl AND declares it has no weight file — "
            "one of the two statements is stale"
        ],
    )


def test_row_two_templates_that_would_claim_one_dump_are_ambiguous(zoo):
    twin = "image_classification/segformer"
    shutil.copy(zoo.template(SEGFORMER), zoo.template(twin))
    assert zoo.template(twin).is_file()
    status, findings = zoo.check()
    assert status == 1
    detail = "segformer.py expects a seed in 2 categories and nothing in seed_index says which"
    assert [f.split(" dump is whose")[0] for f in findings] == [
        f"AMBIGUOUS     {twin}: {detail}",
        f"AMBIGUOUS     {SEGFORMER}: {detail}",
        # Neither may claim it, so nobody does.
        "ORPHAN DUMP   segformer: no seed-expecting template claims it",
    ]
    # The status of an ambiguous stem does not depend on there being an inventory.
    assert zoo.run()[0] == 1


@pytest.fixture
def seedless(zoo):
    """Only the templates that need no dump, so an inventory has nothing to miss."""
    for key, record in zoo.tool.survey(zoo.root).items():
        if record["status"] != zoo.tool.NO_SEED:
            zoo.template(key).unlink()
    assert zoo.run() == (0, [])
    return zoo


def test_row_a_manifest_that_names_no_dump_fails_closed(seedless):
    seedless.write({})
    assert seedless.check() == (1, ["FAIL (fail-closed): the manifest names no live dumps."])


def test_row_a_manifest_of_retired_dumps_only_fails_closed(seedless):
    seedless.write({"segformer": {"status": "retired"}})
    status, findings = seedless.check()
    assert status == 1
    assert findings[1:] == ["FAIL (fail-closed): the manifest names no live dumps (1 retired)."]


def test_row_a_manifest_with_neither_key_fails_closed(seedless):
    seedless.manifest.write_text(json.dumps({"files": {}}))
    assert seedless.check() == (
        1,
        [
            "WARNING       manifest declares neither a `dumps` list nor an `entries` dict — it "
            "names no dumps at all, so it protects nothing.",
            "FAIL (fail-closed): the manifest names no live dumps.",
        ],
    )


def test_row_a_required_inventory_that_is_not_given_is_red(zoo):
    assert zoo.run("--require-dumps", "--manifest", zoo.manifest) == (0, [])
    assert zoo.run() == (0, [])
    assert zoo.run("--require-dumps")[0] == 1


def test_row_an_inventory_path_that_does_not_exist_is_named(zoo):
    zoo.manifest.unlink()
    assert not zoo.manifest.exists()
    assert zoo.check() == (1, [f"--manifest does not exist: {zoo.manifest}"])
    gone = zoo.root / "gone"
    assert zoo.run("--dumps-dir", gone) == (1, [f"--dumps-dir does not exist: {gone}"])


def test_row_a_zoo_with_no_migrated_template_is_not_a_pass(zoo):
    for path in (zoo.root / "model_zoo").rglob("*.py"):
        path.unlink()
    assert not list((zoo.root / "model_zoo").rglob("*.py"))
    assert zoo.check() == (1, ["no migrated templates found — is --zoo pointing at the zoo?"])

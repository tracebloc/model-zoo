# mutates: tools/seed_contract.py
# mutates: tools/derive_seed_excluded.py
"""Mutation rows for ``tools/derive_seed_excluded.py`` and ``tools/seed_contract.py``.

The first builds a template twice and says which of its keys are the head; the second
holds the templates and the weight files to that. Both read real modules or weights, so
these rows need PyTorch and fail where it is missing. Each starts from a small zoo on
which every command passes, makes one change, and asserts the exact finding.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Named by their repo-relative paths: the mutation-coverage gate reads the literal path.
DERIVE = "tools/derive_seed_excluded.py"
CONTRACT = "tools/seed_contract.py"

NET = "image_classification/net"
DECLARED = 'SEED_EXCLUDED_PREFIXES = ("fc.",)\n'
HEAD = "        self.fc = nn.Linear(4, output_classes)\n"
TEMPLATE = f'''\
from torch import nn

{DECLARED}output_classes = 3
num_feature_points = 4


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(num_feature_points, 4)
{HEAD}'''


@pytest.fixture(scope="module")
def tools():
    import torch  # noqa: F401 -- a missing PyTorch fails every row, and skips none

    sys.path.insert(0, str(ROOT / "tools"))
    try:
        loaded = []
        for path in (DERIVE, CONTRACT):
            name = f"{pathlib.Path(path).stem}_rows_tool"
            spec = importlib.util.spec_from_file_location(name, ROOT / path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            loaded.append(module)
    finally:
        sys.path.remove(str(ROOT / "tools"))
    return loaded


class Zoo:
    """One template, its full weights and its seed, and the commands run on them."""

    def __init__(self, tools, root, capsys):
        self.derive_tool, self.contract_tool = tools
        self.root, self.capsys = root, capsys
        self.verdict = root / "verdict.json"
        self.template().parent.mkdir(parents=True)
        self.template().write_text(TEMPLATE)

    def template(self, key=NET):
        category, stem = key.split("/")
        return self.root / "model_zoo" / category / "pytorch" / f"{stem}.py"

    def rewrite(self, old, new, key=NET):
        text = self.template(key).read_text()
        assert text.count(old) == 1
        self.template(key).write_text(text.replace(old, new))
        assert self.template(key).read_text() != text

    def dump(self, folder):
        return self.root / folder / "net/net_weights.pkl"

    def save(self, folder, *keys):
        import torch

        shapes = {"body.weight": (4, 4), "body.bias": (4,), "fc.weight": (3, 4), "fc.bias": (3,)}
        self.dump(folder).parent.mkdir(parents=True, exist_ok=True)
        torch.save({key: torch.zeros(shapes[key]) for key in keys}, self.dump(folder))
        assert self.keys(folder) == set(keys)

    def keys(self, folder):
        import torch

        return set(torch.load(self.dump(folder), weights_only=True))

    def run(self, tool, *args):
        self.capsys.readouterr()
        status = tool.main(["--zoo", str(self.root), *map(str, args)])
        out = self.capsys.readouterr()
        return status, out.out, [line.strip() for line in out.err.splitlines()]

    def derive(self, *args):
        """The exit status and the verdict of every template."""
        self.verdict.unlink(missing_ok=True)
        status, _, _ = self.run(self.derive_tool, "--out", self.verdict, *args)
        return status, json.loads(self.verdict.read_text()) if self.verdict.exists() else None

    def write_verdict(self, **record):
        self.verdict.write_text(json.dumps({NET: record}))

    def contract(self, command, *args):
        return self.run(self.contract_tool, command, *args)

    def check(self):
        return self.contract("check", "--verdict", self.verdict)

    def apply(self):
        return self.contract("apply", "--verdict", self.verdict)

    def strip(self):
        shutil.rmtree(self.root / "stripped", ignore_errors=True)
        return self.contract(
            "strip", "--weights", self.root / "full", "--dest", self.root / "stripped"
        )

    def audit(self):
        return self.contract("audit", "--weights", self.root / "seeds")


BACKBONE = ("body.weight", "body.bias")
FULL = (*BACKBONE, "fc.weight", "fc.bias")


@pytest.fixture
def zoo(tools, tmp_path, capsys):
    zoo = Zoo(tools, tmp_path, capsys)
    zoo.save("full", *FULL)
    zoo.save("seeds", *BACKBONE)
    status, verdict = zoo.derive()
    assert status == 0
    assert verdict == {
        NET: {
            "status": "OK",
            "prefixes": ["fc."],
            "keys": ["fc.bias", "fc.weight"],
            "tensors": 4,
            "category": "image_classification",
        }
    }
    for command in (zoo.check, zoo.apply, zoo.strip, zoo.audit):
        status, _, err = command()
        assert (status, err) == (0, []), command.__name__
    assert zoo.template().read_text() == TEMPLATE
    assert zoo.keys("stripped") == set(BACKBONE)
    return zoo


# --- derive_seed_excluded.py --------------------------------------------------


def test_row_a_renamed_head_moves_the_derived_prefix(zoo):
    zoo.rewrite("self.fc =", "self.head =")
    record = zoo.derive()[1][NET]
    assert (record["status"], record["prefixes"]) == ("OK", ["head."])
    assert zoo.check()[0] == 1


def test_row_a_head_of_a_fixed_size_is_no_head(zoo):
    zoo.rewrite("nn.Linear(4, output_classes)", "nn.Linear(4, 3)")
    record = zoo.derive()[1][NET]
    assert (record["status"], record["prefixes"]) == ("NO_HEAD", [])


def test_row_a_template_without_the_class_constant_is_told_apart(zoo):
    zoo.rewrite("output_classes = 3\n", "CLASSES = 3\n")
    zoo.rewrite("nn.Linear(4, output_classes)", "nn.Linear(4, CLASSES)")
    assert zoo.derive()[1][NET]["status"] == "NO_CLASS_CONSTANT"


def test_row_a_class_count_that_changes_the_keys_is_inconclusive(zoo):
    zoo.rewrite(
        "nn.Linear(4, output_classes)",
        "nn.ModuleList(nn.Linear(4, 1) for _ in range(output_classes))",
    )
    record = zoo.derive()[1][NET]
    assert record["status"] == "INCONCLUSIVE" and "prefixes" not in record
    assert record["only_a"] == []
    assert record["only_b"][0] == "fc.10.bias"


def test_row_a_template_that_does_not_build_is_named(zoo):
    zoo.rewrite("class MyModel(", "class Model(")
    assert zoo.derive()[1][NET] == {
        "status": "BUILD_FAIL",
        "error": "RuntimeError: no MyModel / main_class entry point",
        "category": "image_classification",
    }


def test_row_a_constant_that_sizes_the_input_is_not_the_head(zoo):
    """``num_feature_points`` is an output for keypoints and an input everywhere else."""
    for category, prefixes in (
        ("tabular_classification", ["fc."]),
        ("keypoint_detection", ["body.", "fc."]),
    ):
        key = f"{category}/net"
        zoo.template(key).parent.mkdir(parents=True)
        shutil.copy(zoo.template(), zoo.template(key))
        assert zoo.derive()[1][key]["prefixes"] == prefixes


def test_row_a_template_too_big_for_ci_is_not_built(zoo):
    listed = zoo.root / "tests/test_model_contract.py"
    listed.parent.mkdir()
    listed.write_text('_TOO_LARGE_FOR_CI_RAM = {"image_classification/pytorch/net.py"}\n')
    zoo.rewrite("super().__init__()", "raise AssertionError('built')")
    assert zoo.derive()[1][NET]["status"] == "SKIPPED_CI_RAM"


def test_row_a_misspelt_only_name_derives_nothing_and_is_not_a_pass(zoo):
    assert zoo.derive("--only", "net")[0] == 0
    assert zoo.derive("--only", "nett") == (2, None)


# --- seed_contract.py check ---------------------------------------------------


def assert_check_names(zoo, finding):
    status, out, err = zoo.check()
    assert status == 1
    assert "1 drifted" in out
    assert err[1:3] == ["SEED_EXCLUDED_PREFIXES disagrees with what the template actually builds:",
                        finding]


def test_row_a_declaration_that_is_not_the_head_is_named(zoo):
    zoo.rewrite(DECLARED, 'SEED_EXCLUDED_PREFIXES = ("head.",)\n')
    assert_check_names(zoo, f"{NET}: declares ('head.',), derivation says ('fc.',)")


@pytest.mark.parametrize("status", ["NO_HEAD", "NO_CLASS_CONSTANT"])
def test_row_a_declaration_of_a_head_that_is_not_there_is_named(zoo, status):
    zoo.write_verdict(status=status)
    assert_check_names(
        zoo,
        f"{NET}: declares ('fc.',) but the derivation finds no class-dependent parameter "
        f"({status})",
    )


@pytest.mark.parametrize("status", ["INCONCLUSIVE", "BUILD_FAIL"])
def test_row_a_template_that_could_not_be_derived_is_named(zoo, status):
    zoo.write_verdict(status=status)
    assert_check_names(zoo, f"{NET}: derivation returned {status} — cannot be checked")


def test_row_a_verdict_for_a_template_that_is_gone_is_named(zoo):
    zoo.template().unlink()
    assert_check_names(zoo, f"{NET}: template not found at {zoo.template()}")


def test_row_a_verdict_that_names_no_template_is_not_a_pass(zoo):
    zoo.verdict.write_text("{}")
    status, _, err = zoo.check()
    assert (status, err) == (2, ["the verdict names no template, and that is not a pass"])


# --- seed_contract.py apply ---------------------------------------------------


def test_row_a_missing_declaration_is_written_where_the_tools_read_it(zoo):
    zoo.rewrite(DECLARED, "")
    status, out, err = zoo.apply()
    assert (status, err) == (0, [])
    assert "1 written" in out
    assert zoo.template().read_text().count(DECLARED) == 1
    assert zoo.check()[0] == 0


@pytest.mark.parametrize(
    ("record", "finding"),
    [
        ({"status": "OK", "prefixes": ["head."]},
         f"{NET}: declares ('fc.',), derivation says ('head.',)"),
        ({"status": "INCONCLUSIVE"}, f"{NET}: INCONCLUSIVE"),
    ],
    ids=["other-head", "inconclusive"],
)
def test_row_a_verdict_apply_must_not_write_is_named(zoo, record, finding):
    zoo.write_verdict(**record)
    status, _, err = zoo.apply()
    assert (status, err[1:]) == (1, ["1 NOT patched — each needs a look:", finding])
    assert zoo.template().read_text() == TEMPLATE


# --- seed_contract.py strip and audit -----------------------------------------


def test_row_weights_without_the_declared_head_are_named_by_strip(zoo):
    zoo.save("full", *BACKBONE)
    status, _, err = zoo.strip()
    assert (status, err[1:]) == (
        1, ["1 problem(s):", "net: declares ('fc.',) but no dump key matches"]
    )
    assert not zoo.dump("stripped").exists()


def test_row_a_folder_without_its_weights_is_named_by_strip(zoo):
    zoo.dump("full").unlink()
    status, _, err = zoo.strip()
    assert (status, err[2:]) == (1, [f"net: no dump at {zoo.dump('full')}"])


def test_row_weights_no_template_claims_are_named(zoo):
    zoo.template().rename(zoo.template("image_classification/other"))
    finding = "net: no template named net.py in the zoo"
    status, _, err = zoo.strip()
    assert (status, err[2:]) == (1, [finding])
    status, _, err = zoo.audit()
    assert (status, err) == (1, [f"unresolved: {finding}"])


def test_row_a_head_left_in_a_seed_is_named_by_audit(zoo):
    zoo.save("seeds", *BACKBONE, "fc.bias")
    status, out, err = zoo.audit()
    assert status == 1
    assert "1 carrying a declared head" in out
    assert err[-1] == "net: 1 declared head key(s), e.g. ['fc.bias']"


def test_row_an_audit_of_no_weights_is_not_a_pass(zoo):
    zoo.dump("seeds").unlink()
    status, _, err = zoo.audit()
    assert status == 2
    assert err == [
        f"no *_weights.pkl under {zoo.root / 'seeds'}: nothing audited, and that is not a pass"
    ]

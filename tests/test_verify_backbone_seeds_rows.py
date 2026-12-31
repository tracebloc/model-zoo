# mutates: tools/verify_backbone_seeds.py
"""Mutation rows for ``tools/verify_backbone_seeds.py``.

The tool builds a template and loads a seed into it, so these rows need PyTorch: each
imports it, and fails where it is missing. Each starts from a small template and its
backbone-only seed, on which the tool passes, makes one change, and asserts the exact
record the tool writes for that seed.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Named by its repo-relative path: the mutation-coverage gate reads the literal path.
TOOL = "tools/verify_backbone_seeds.py"

TEMPLATE = '''\
from torch import nn

SEED_EXCLUDED_PREFIXES = ("fc.",)
output_classes = 3


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(4, 4)
        self.fc = nn.Linear(4, output_classes)
'''


@pytest.fixture(scope="module")
def tool():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("verify_backbone_rows_tool", ROOT / TOOL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "tools"))
    return module


class Seeds:
    """One template, ``image_classification/net``, its seed, and the tool run on both."""

    def __init__(self, tool, root, capsys):
        self.tool, self.root, self.capsys = tool, root, capsys
        self.template = root / "model_zoo/image_classification/pytorch/net.py"
        self.template.parent.mkdir(parents=True)
        self.template.write_text(TEMPLATE)
        self.dump = root / "seeds/net/net_weights.pkl"
        self.dump.parent.mkdir(parents=True)

    def save(self, **shapes):
        """The seed's keys and shapes; ``__`` in a name is a dot."""
        import torch

        state = {name.replace("__", "."): torch.zeros(shape) for name, shape in shapes.items()}
        torch.save(state, self.dump)
        loaded = torch.load(self.dump, weights_only=True)
        assert {k: tuple(v.shape) for k, v in loaded.items()} == {
            name.replace("__", "."): shape for name, shape in shapes.items()
        }

    def verify(self):
        """The exit status, the record of each dump, and the printed summary."""
        out = self.root / "out.json"
        self.capsys.readouterr()
        status = self.tool.main(
            ["--zoo", str(self.root), "--weights", str(self.root / "seeds"), "--out", str(out)]
        )
        summary = self.capsys.readouterr().out.splitlines()[-1]
        return status, json.loads(out.read_text()), summary


BACKBONE = {"body__weight": (4, 4), "body__bias": (4,)}


@pytest.fixture
def seeds(tool, tmp_path, capsys):
    seeds = Seeds(tool, tmp_path, capsys)
    seeds.save(**BACKBONE)
    status, records, summary = seeds.verify()
    assert (status, summary) == (0, "=== at output_classes=7 — OK=1 ===")
    assert records == {
        "net": {"status": "OK", "detail": "2 declared head key(s) left fresh", "prefixes": ["fc."]}
    }
    return seeds


def assert_red(seeds, status, detail):
    code, records, summary = seeds.verify()
    assert code == 1
    assert (records["net"]["status"], records["net"]["detail"]) == (status, detail)
    assert summary == f"=== at output_classes=7 — {status}=1 ==="


def test_row_a_key_the_model_does_not_have_is_named(seeds):
    seeds.save(**BACKBONE, other__weight=(1,))
    assert_red(
        seeds,
        "CONTRACT_FAIL",
        "1 unexpected key(s), e.g. ['other.weight'] — this dump does not belong to this model",
    )


def test_row_a_missing_backbone_key_is_named(seeds):
    seeds.save(body__weight=(4, 4))
    assert_red(
        seeds,
        "CONTRACT_FAIL",
        "1 key(s) missing that the template did not declare, e.g. ['body.bias'] — these would "
        "silently keep their fresh init",
    )


def test_row_a_head_the_template_no_longer_declares_is_named(seeds):
    declared = 'SEED_EXCLUDED_PREFIXES = ("fc.",)\n'
    text = seeds.template.read_text()
    assert text.count(declared) == 1
    seeds.template.write_text(text.replace(declared, ""))
    assert seeds.template.read_text() != text
    assert_red(
        seeds,
        "CONTRACT_FAIL",
        "2 key(s) missing that the template did not declare, e.g. ['fc.weight', 'fc.bias'] — "
        "these would silently keep their fresh init",
    )


@pytest.mark.parametrize(
    ("change", "mismatch"),
    [
        # The head left in, at the class count the template declares.
        ({"fc__weight": (3, 4), "fc__bias": (3,)}, "size mismatch for fc.weight"),
        ({"body__weight": (4, 5)}, "size mismatch for body.weight"),
    ],
    ids=["head-left-in", "backbone-shape"],
)
def test_row_a_shape_the_model_does_not_have_is_named(seeds, change, mismatch):
    seeds.save(**{**BACKBONE, **change})
    code, records, summary = seeds.verify()
    assert (code, summary) == (1, "=== at output_classes=7 — LOAD_FAIL=1 ===")
    assert records["net"]["status"] == "LOAD_FAIL"
    assert mismatch in records["net"]["detail"]


def test_row_a_seed_folder_without_its_file_is_named(seeds):
    seeds.dump.unlink()
    assert not seeds.dump.exists()
    assert_red(seeds, "NO_DUMP", str(seeds.dump))


def test_row_a_seed_no_template_claims_is_named(seeds):
    seeds.template.rename(seeds.template.with_name("other.py"))
    assert not seeds.template.exists()
    assert_red(seeds, "AMBIGUOUS", "net: no template named net.py in the zoo")


def test_row_no_seed_at_all_is_not_a_pass(seeds):
    seeds.dump.unlink()
    seeds.dump.parent.rmdir()
    assert not list((seeds.root / "seeds").iterdir())
    code, records, _ = seeds.verify()
    assert (code, records) == (1, {})

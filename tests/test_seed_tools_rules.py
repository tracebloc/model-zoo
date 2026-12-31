"""The rules of the seed tools, each on a small zoo built here.

``tools/seed_contract.py`` (``apply``, ``check``, ``strip``), ``tools/derive_seed_excluded.py``,
``tools/verify_backbone_seeds.py`` and ``tools/sync_zoo_weights.py`` are run as a
person runs them, and judged on their exit status and what they name.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]

HEADED = '''\
from torch import nn

SEED_EXCLUDED_PREFIXES = ("fc.",)
framework = "pytorch"
main_class = "MyModel"
output_classes = 3


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(4, 4)
        self.fc = nn.Linear(4, output_classes)
'''


def run(tool: str, *args, env=None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "tools" / tool), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, **(env or {})},
    )


UNDECLARED = HEADED.replace('SEED_EXCLUDED_PREFIXES = ("fc.",)\n', "")

# The same head one level down, beside a layer that is not the head.
NESTED = '''\
from torch import nn

framework = "pytorch"
main_class = "MyModel"
output_classes = 3


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.ModuleDict(
            {"body": nn.Linear(4, 4), "fc": nn.Linear(4, output_classes)}
        )
'''


def make_zoo(root: pathlib.Path, source: str = HEADED) -> pathlib.Path:
    """A zoo of one template, ``image_classification/net``."""
    folder = root / "model_zoo" / "image_classification" / "pytorch"
    folder.mkdir(parents=True)
    (folder / "net.py").write_text(source)
    return root


# --- seed_contract.py check -------------------------------------------------


def check(zoo, verdict: dict) -> subprocess.CompletedProcess:
    path = zoo / "verdict.json"
    path.write_text(json.dumps(verdict))
    return run("seed_contract.py", "--zoo", zoo, "check", "--verdict", path)


def derived(**record) -> dict:
    return {"image_classification/net": record}


def test_check_passes_when_the_declared_head_is_the_derived_one(tmp_path):
    out = check(make_zoo(tmp_path), derived(status="OK", prefixes=["fc."]))
    assert out.returncode == 0, out.stderr
    assert "1 template(s) checked, 0 drifted" in out.stdout


def test_check_names_a_declared_head_that_is_not_the_derived_one(tmp_path):
    out = check(make_zoo(tmp_path), derived(status="OK", prefixes=["head."]))
    assert out.returncode == 1, out.stdout
    assert "net: declares ('fc.',), derivation says ('head.',)" in out.stderr


@pytest.mark.parametrize("status", ["NO_HEAD", "NO_CLASS_CONSTANT"])
def test_check_names_a_declared_head_the_template_does_not_have(tmp_path, status):
    out = check(make_zoo(tmp_path), derived(status=status))
    assert out.returncode == 1, out.stdout
    assert "the derivation finds no class-dependent parameter" in out.stderr


def test_check_of_a_verdict_that_names_no_template_is_not_a_pass(tmp_path):
    out = check(make_zoo(tmp_path), {})
    assert out.returncode == 2, out.stdout
    assert "names no template" in out.stderr


def test_check_reports_a_skipped_template_and_does_not_fail_on_it(tmp_path):
    out = check(make_zoo(tmp_path), derived(status="SKIPPED_CI_RAM"))
    assert out.returncode == 0, out.stderr
    assert "0 template(s) checked" in out.stdout
    assert "skipped: image_classification/net" in out.stdout


# --- seed_contract.py apply -------------------------------------------------


def apply(zoo, verdict: dict, *flags) -> subprocess.CompletedProcess:
    path = zoo / "verdict.json"
    path.write_text(json.dumps(verdict))
    return run("seed_contract.py", "--zoo", zoo, *flags, "apply", "--verdict", path)


def template(zoo: pathlib.Path) -> pathlib.Path:
    return zoo / "model_zoo" / "image_classification" / "pytorch" / "net.py"


def test_apply_writes_the_derived_head_into_the_template(tmp_path):
    zoo = make_zoo(tmp_path, UNDECLARED)
    verdict = derived(status="OK", prefixes=["fc."])
    out = apply(zoo, verdict)
    assert out.returncode == 0, out.stderr
    assert "1 written, 0 skipped" in out.stdout
    source = template(zoo).read_text()
    # After the imports, and nothing else in the file changed.
    before, after = source.split('SEED_EXCLUDED_PREFIXES = ("fc.",)\n')
    imports, rest = UNDECLARED.split("\n", 1)
    assert before.startswith(imports + "\n") and after == rest
    assert check(zoo, verdict).returncode == 0

    again = apply(zoo, verdict)
    assert (again.returncode, "0 written, 1 skipped" in again.stdout) == (0, True)
    assert template(zoo).read_text() == source


def test_apply_dry_run_writes_nothing(tmp_path):
    zoo = make_zoo(tmp_path, UNDECLARED)
    out = apply(zoo, derived(status="OK", prefixes=["fc."]), "--dry-run")
    assert out.returncode == 0, out.stderr
    assert "would write image_classification/net" in out.stdout
    assert template(zoo).read_text() == UNDECLARED


@pytest.mark.parametrize(
    "record", [{"status": "OK", "prefixes": ["head."]}, {"status": "INCONCLUSIVE"}]
)
def test_apply_leaves_a_template_it_cannot_settle_and_names_it(tmp_path, record):
    zoo = make_zoo(tmp_path)
    out = apply(zoo, derived(**record))
    assert out.returncode == 1, out.stdout
    assert "1 NOT patched" in out.stderr and "image_classification/net" in out.stderr
    assert template(zoo).read_text() == HEADED


# --- the tools that read weights --------------------------------------------


def save(folder: pathlib.Path, keep=lambda key: True, extra=()) -> None:
    """``folder/net/net_weights.pkl``: the template's own keys, filtered."""
    torch = pytest.importorskip("torch")
    state = {
        "body.weight": torch.zeros(4, 4),
        "body.bias": torch.zeros(4),
        "fc.weight": torch.zeros(3, 4),
        "fc.bias": torch.zeros(3),
    }
    state = {k: v for k, v in state.items() if keep(k)}
    state.update({k: torch.zeros(1) for k in extra})
    (folder / "net").mkdir(parents=True)
    torch.save(state, folder / "net" / "net_weights.pkl")


def is_body(key: str) -> bool:
    return key.startswith("body.")


def strip(tmp_path) -> subprocess.CompletedProcess:
    return run(
        "seed_contract.py", "--zoo", tmp_path, "strip",
        "--weights", tmp_path / "full", "--dest", tmp_path / "seeds",
    )


def test_strip_removes_the_declared_head(tmp_path):
    torch = pytest.importorskip("torch")
    make_zoo(tmp_path)
    save(tmp_path / "full")
    out = strip(tmp_path)
    assert out.returncode == 0, out.stderr
    seed = torch.load(tmp_path / "seeds/net/net_weights.pkl", weights_only=True)
    assert sorted(seed) == ["body.bias", "body.weight"]


def test_strip_names_a_declared_head_the_dump_does_not_hold(tmp_path):
    make_zoo(tmp_path)
    save(tmp_path / "full", keep=is_body)
    out = strip(tmp_path)
    assert out.returncode == 1, out.stdout
    assert "net: declares ('fc.',) but no dump key matches" in out.stderr


def verify(tmp_path) -> subprocess.CompletedProcess:
    return run("verify_backbone_seeds.py", "--zoo", tmp_path, "--weights", tmp_path / "seeds")


def test_a_backbone_only_seed_verifies(tmp_path):
    make_zoo(tmp_path)
    save(tmp_path / "seeds", keep=is_body)
    out = verify(tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "OK=1" in out.stdout


@pytest.mark.parametrize(
    "keep, extra, reason",
    [
        (is_body, ("other.weight",), "1 unexpected key(s)"),
        (lambda key: key == "body.weight", (), "missing that the template did not declare"),
    ],
)
def test_a_seed_that_is_not_the_templates_backbone_is_red(tmp_path, keep, extra, reason):
    make_zoo(tmp_path)
    save(tmp_path / "seeds", keep=keep, extra=extra)
    out = verify(tmp_path)
    assert out.returncode == 1, out.stdout + out.stderr
    assert reason in out.stdout


# --- derive_seed_excluded.py ------------------------------------------------


def derive(tmp_path) -> dict:
    verdict = tmp_path / "derived.json"
    out = run("derive_seed_excluded.py", "--zoo", tmp_path, "--out", verdict)
    assert out.returncode == 0, out.stderr
    return json.loads(verdict.read_text())["image_classification/net"]


def test_derive_finds_the_layer_sized_by_the_class_count(tmp_path):
    pytest.importorskip("torch")
    record = derive(make_zoo(tmp_path))
    assert (record["status"], record["prefixes"]) == ("OK", ["fc."])


def test_derive_names_a_nested_head_and_not_the_layers_beside_it(tmp_path):
    pytest.importorskip("torch")
    record = derive(make_zoo(tmp_path, NESTED))
    assert (record["status"], record["prefixes"]) == ("OK", ["net.fc."])


def test_derive_is_inconclusive_when_the_class_count_changes_the_keys(tmp_path):
    pytest.importorskip("torch")
    one_layer = "nn.Linear(4, output_classes)"
    per_class = "nn.ModuleList(nn.Linear(4, 1) for _ in range(output_classes))"
    assert one_layer in HEADED
    assert derive(make_zoo(tmp_path, HEADED.replace(one_layer, per_class)))["status"] == "INCONCLUSIVE"


# --- sync_zoo_weights.py ----------------------------------------------------


@pytest.fixture
def staging(tmp_path):
    folder = tmp_path / "staging"
    (folder / "net").mkdir(parents=True)
    (folder / "net" / "net_weights.pkl").write_bytes(b"weights")
    assert run("sync_zoo_weights.py", "--staging", folder, "manifest").returncode == 0
    return folder


def test_verify_accepts_the_files_the_manifest_was_built_from(staging):
    assert run("sync_zoo_weights.py", "--staging", staging, "verify").returncode == 0


def test_verify_is_red_on_a_changed_and_on_a_missing_file(staging):
    dump = staging / "net" / "net_weights.pkl"
    dump.write_bytes(b"other")
    changed = run("sync_zoo_weights.py", "--staging", staging, "verify")
    assert (changed.returncode, "MISMATCH net" in changed.stdout) == (1, True)
    dump.unlink()
    missing = run("sync_zoo_weights.py", "--staging", staging, "verify")
    assert (missing.returncode, "MISSING  net" in missing.stdout) == (1, True)


def test_upload_addresses_a_dump_by_its_hash(staging, tmp_path):
    aws = tmp_path / "bin" / "aws"
    aws.parent.mkdir()
    aws.write_text('#!/bin/sh\necho "$@" >> "$AWS_CALLS"\n')
    aws.chmod(0o755)
    calls = tmp_path / "calls"
    out = run(
        "sync_zoo_weights.py", "--staging", staging, "upload",
        env={
            "PATH": f"{aws.parent}{os.pathsep}{os.environ['PATH']}",
            "AWS_CALLS": str(calls),
            "TRACEBLOC_ZOO_WEIGHTS_URI": "s3://test-bucket/zoo-weights",
        },
    )
    assert out.returncode == 0, out.stderr
    sha = json.loads((staging / "manifest.json").read_text())["entries"]["net"]["sha256"]
    dump, manifest = (line.split()[-1] for line in calls.read_text().splitlines())
    assert dump == f"s3://test-bucket/zoo-weights/net/{sha[:12]}/net_weights.pkl"
    assert manifest == "s3://test-bucket/zoo-weights/manifest.json"

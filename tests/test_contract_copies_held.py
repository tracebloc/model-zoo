"""Every vendored contract copy is registered, pinned, and held to its pin.

Offline, in ci.yml's required ``category-contract``: a copy names its producer,
the commit and source blobs it was derived from, and the digest of its contract
fields as ``tools/contract_copies.py --write`` wrote them. The comparison with
the producer's moving branches is ``.github/workflows/contract-drift.yml``'s,
required nowhere; the tests below hold that workflow to the registry, so a
source the registry adds cannot go unread there.
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import urllib.request
from urllib.parse import urlsplit

import contract_copies_fixtures as fx
import pytest
import test_vendored_contract_carries_no_internal_refs as refs
import workflow_text as wf

ROOT = fx.ROOT
tool = fx.load_tool()
CONTRACTS = ROOT / "tests" / "contracts"
DRIFT = ROOT / ".github" / "workflows" / "contract-drift.yml"
CI = ROOT / ".github" / "workflows" / "ci.yml"


def _listed() -> set[str]:
    return {
        p.relative_to(CONTRACTS).as_posix()
        for p in CONTRACTS.rglob("*")
        if p.is_file() and p.name != "README.md"
    }


# ── the committed copies ───────────────────────────────────────────────────


def test_every_copy_under_tests_contracts_is_registered():
    listed = _listed()
    assert listed, "no copies under tests/contracts -- nothing was checked"
    registered = {c.file for c in tool.COPIES} | set(tool.HELD_ELSEWHERE)
    assert listed - registered == set(), "a copy no tool holds"
    assert registered - listed == set(), "a registered copy that is not there"


def test_a_copy_held_elsewhere_names_a_tool_that_exists():
    for file, holder in tool.HELD_ELSEWHERE.items():
        assert (ROOT / holder).is_file(), f"{file} is held by {holder}, which does not exist"


@pytest.mark.parametrize("copy", tool.COPIES, ids=lambda c: c.file)
def test_every_copy_is_held_to_its_pin(copy):
    doc = tool.load_doc(CONTRACTS / copy.file)
    assert tool.pin_findings(doc, copy) == []


def test_an_absent_copy_is_a_refusal(tmp_path):
    with pytest.raises(tool.Refusal):
        tool.load_doc(tmp_path / "absent.json")
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(tool.Refusal):
        tool.load_doc(tmp_path / "bad.json")


def test_a_copy_without_its_contract_field_is_a_refusal():
    with pytest.raises(tool.Refusal):
        tool.pin_findings({"generated_from": {}}, tool.COPIES[0])


def test_blob_sha_is_gits(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"some bytes\n")
    git = subprocess.run(["git", "hash-object", str(path)], capture_output=True, text=True, check=True)
    assert tool.blob_sha(path.read_bytes()) == git.stdout.strip()


# ── the derivations ────────────────────────────────────────────────────────


def test_each_derivation_reads_the_producers_shape():
    src = {r: {p: t.encode() for p, t in f.items()} for r, f in fx.sources().items()}
    by = {c.file: c.derive({p: src[c.repo][p] for p in c.paths}) for c in tool.COPIES}
    assert by["tracebloc_backend/model_type_choices.v1.json"] == {
        "choices": [{"value": "beta", "label": "Beta Model"}, {"value": "alpha", "label": "Alpha Model"}],
        "accepted_model_type_values": ["alpha", "beta"],
        "blank_is_accepted": True,
    }
    assert by["tracebloc_backend/framework_choices.v1.json"] == {
        "choices": [{"value": "torchlike", "label": "TorchLike"}],
        "accepted_framework_values": ["torchlike"],
        "blank_is_accepted": False,
    }
    assert by["tracebloc_backend/upload_import_allowlist.v1.json"] == {
        "allowed_top_level_packages": ["functools", "math", "torch"],
        "admitted_members": {"functools": ["partial", "wraps"]},
    }
    assert by["tracebloc_backend/hub_loader_refusal.v1.json"] == {
        "method_names": ["fetch_me"],
        "calls": ["torch.zz.get"],
        "call_prefixes": ["torch.zz."],
        "fetch_sink_names": ["sink_a", "sink_b"],
        "getattr_sink_names": ["load"],
        "getattr_receiver_roots": ["torch"],
        "library_loader_names": {"torch": ["from_file"]},
    }
    assert by["tracebloc_engine/object_detection_families.v2.json"] == {
        "version": 2,
        "families": [{"family": "alpha", "aliases": ["a"], "training_supported": True, "handler": "h.alpha"}],
        "accepted_model_type_values": ["alpha"],
        "not_accepted": {"examples": ["gamma"]},
    }
    assert by["tracebloc_sdk/sklearn_model_types.v1.json"] == {
        "accepted_by_family": {"classifier": ["linear", "naive", "tree"], "regression": ["linear", "svm"]}
    }


@pytest.mark.parametrize("copy", tool.COPIES, ids=lambda c: c.file)
@pytest.mark.parametrize("body", [b"", b"x = 1\n", b"{}", b"\xff"], ids=["empty", "no-symbol", "empty-json", "binary"])
def test_a_source_that_is_not_the_producers_is_a_refusal(copy, body):
    with pytest.raises(tool.Refusal):
        copy.derive({p: body for p in copy.paths})


@pytest.mark.parametrize("enum", ["model_type", "framework"])
@pytest.mark.parametrize(
    "break_it",
    [
        lambda doc, e: doc.update(version="2"),
        lambda doc, e: doc["enums"].pop(e),
        lambda doc, e: doc["enums"][e].pop("blank_allowed"),
        lambda doc, e: doc["enums"][e].update(blank_allowed="no"),
        lambda doc, e: doc["enums"][e]["values"][0].pop("id"),
        lambda doc, e: doc["enums"][e].update(values=[]),
        lambda doc, e: doc["enums"][e]["values"].append(dict(doc["enums"][e]["values"][0])),
    ],
    ids=["another-version", "no-block", "no-blank-flag", "blank-not-bool", "value-without-id", "no-values",
         "duplicated-value"],
)
def test_a_published_enum_in_another_shape_is_a_refusal(enum, break_it):
    doc = json.loads(fx.SHARED_ENUMS)
    break_it(doc, enum)
    derive = {"model_type": tool.derive_model_types, "framework": tool.derive_frameworks}[enum]
    with pytest.raises(tool.Refusal):
        derive({tool.SHARED_ENUMS: json.dumps(doc).encode()})


def _scan_with(change) -> bytes:
    doc = json.loads(fx.UPLOAD_SCAN)
    change(doc)
    return json.dumps(doc).encode()


SCAN_BREAKS = {
    "another-version": lambda d: d.update(version="2"),
    "no-allowlist": lambda d: d.pop("import_allowlist"),
    "packages-not-a-list": lambda d: d["import_allowlist"].update(packages="torch"),
    "duplicated-package": lambda d: d["import_allowlist"]["packages"].append("torch"),
    "members-of-an-unlisted-package": lambda d: d["import_allowlist"]["member_restricted"].update(os=["path"]),
    "no-members": lambda d: d["import_allowlist"].update(member_restricted={}),
    "no-hub-block": lambda d: d.pop("hub_loader_refusal"),
    "no-method-names": lambda d: d["hub_loader_refusal"].pop("method_names"),
    "empty-calls": lambda d: d["hub_loader_refusal"].update(calls=[]),
    "loaders-not-an-object": lambda d: d["hub_loader_refusal"].update(library_loader_names=["from_file"]),
    "a-loader-list-empty": lambda d: d["hub_loader_refusal"]["library_loader_names"].update(numpy=[]),
}


@pytest.mark.parametrize("derive", ["derive_upload_imports", "derive_hub_refusal"])
@pytest.mark.parametrize("brk", sorted(SCAN_BREAKS))
def test_a_published_scan_in_another_shape_is_a_refusal(derive, brk):
    """Every break refuses whichever copy reads the broken block; the version refuses both."""
    body = _scan_with(SCAN_BREAKS[brk])
    reads = {"derive_upload_imports": "import_allowlist", "derive_hub_refusal": "hub_loader_refusal"}[derive]
    touched = brk == "another-version" or json.loads(body).get(reads) != fx.UPLOAD_SCAN_DOC[reads]
    if not touched:
        getattr(tool, derive)({"s.json": body})
        return
    with pytest.raises(tool.Refusal):
        getattr(tool, derive)({"s.json": body})


def test_a_model_type_compared_either_way_round_is_derived():
    src = {
        "skl_tabular_base.py": b"""\
class B:
    _ensemble_prefixes = {}

    def average_estimators(self, models, model_type, ensemble_cls):
        if "linear" == model_type or self.model_type in ("ridge",):
            return 1
""",
    }
    assert tool.derive_sklearn_types(src)["accepted_by_family"] == {
        "classifier": ["linear", "ridge"],
        "regression": ["linear", "ridge"],
    }


def test_the_scrub_is_the_public_copy_tests_pattern():
    assert tool.ISSUE_REF.pattern == refs.ISSUE_REF.pattern


def test_a_partial_tree_still_reads_the_rest_with_a_token(monkeypatch, tmp_path):
    trees = fx.producer_tree(tmp_path / "p")
    seen = []
    monkeypatch.setattr(tool, "_token", lambda: "t0ken")
    monkeypatch.setattr(tool, "resolve", lambda repo, ref, token: seen.append(token) or (_ for _ in ()).throw(tool.Refusal("stop")))
    assert tool.run(["--tree", f"backend={trees['backend']}"]) == 2
    assert seen == ["t0ken"]


# ── the comparison, end to end, on a producer checkout ─────────────────────


def test_copies_derived_from_a_tree_agree_with_it(tmp_path):
    trees = fx.producer_tree(tmp_path / "p")
    copies = fx.rendered_copies(tool, trees, tmp_path / "c")
    assert tool.run(["--copies", str(copies), *fx.tree_args(trees)]) == 0


def test_a_producer_change_is_drift_naming_the_copy_and_field_only(tmp_path, capsys):
    trees = fx.producer_tree(tmp_path / "p")
    copies = fx.rendered_copies(tool, trees, tmp_path / "c")
    scan = trees["backend"] / tool.UPLOAD_SCAN
    scan.write_bytes(_scan_with(lambda d: d["import_allowlist"]["packages"].append("zz_unpublished")))
    assert tool.run(["--copies", str(copies), *fx.tree_args(trees)]) == 1
    err = capsys.readouterr().err
    assert "DRIFT: tracebloc_backend/upload_import_allowlist.v1.json: allowed_top_level_packages" in err
    assert "zz_unpublished" not in err, "a producer value reached the log"


def test_an_absent_source_is_a_refusal_not_a_verdict(tmp_path):
    trees = fx.producer_tree(tmp_path / "p")
    copies = fx.rendered_copies(tool, trees, tmp_path / "c")
    (trees["tracebloc-engine"] / "core/schema/object_detection_families.v2.json").unlink()
    assert tool.run(["--copies", str(copies), *fx.tree_args(trees)]) == 2


def test_write_scrubs_a_tracker_reference_from_an_upstream_note(tmp_path):
    trees = fx.producer_tree(tmp_path / "p")
    copies = fx.rendered_copies(tool, trees, tmp_path / "c")
    text = (copies / "tracebloc_engine/object_detection_families.v2.json").read_text()
    assert "#12" not in text and tool.PLACEHOLDER in text


@pytest.mark.parametrize("argv", [["--write"], ["--write", "--ref", "v1.2.3"], ["--write", "--ref", "develop", "--tree", "backend=/x"]])
def test_write_takes_a_producer_branch_over_the_network_only(argv):
    assert tool.run(argv) == 2


# ── reading the producer ───────────────────────────────────────────────────


class _Producer:
    """The GitHub API as the tool reads it: ``sha`` for every ref, and the
    sources of ``trees`` at every commit. Records each path it is asked for,
    and each ref it is asked to resolve or read."""

    def __init__(self, trees, sha="a" * 40):
        self.trees, self.sha, self.asked = trees, sha, []
        self.resolved, self.read_at = set(), set()

    def open(self, request, timeout):
        url = urlsplit(request.full_url)
        path = url.path
        self.asked.append(path)
        _, repos, owner, repo, kind, rest = path.split("/", 5)
        assert (repos, owner) == ("repos", tool.OWNER), path
        if kind == "commits":
            self.resolved.add(rest)
            return io.BytesIO(self.sha.encode())
        assert kind == "contents", path
        self.read_at.add(url.query)
        return io.BytesIO((self.trees[repo] / rest).read_bytes())


@pytest.fixture
def producer(monkeypatch, tmp_path):
    """A synthetic producer answering over HTTP, and copies pinned to it."""
    served = _Producer(fx.producer_tree(tmp_path / "p"))
    served.copies = fx.rendered_copies(tool, served.trees, tmp_path / "c")
    monkeypatch.setattr(tool, "_token", lambda: None)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: served)
    return served


@pytest.mark.parametrize("ref", [[], ["--ref", "develop"]], ids=["pinned", "branch"])
def test_copies_agree_with_the_producer_read_over_http(producer, ref):
    assert tool.run(["--copies", str(producer.copies), *ref]) == 0
    read = {p.split("/", 5)[5] for p in producer.asked if "/contents/" in p}
    assert read == {p for c in tool.COPIES for p in c.paths}
    # ``rendered_copies`` pins this commit; every source is read at the id it resolves to.
    assert producer.resolved == ({"develop"} if ref else {"0" * 40})
    assert producer.read_at == {f"ref={producer.sha}"}


@pytest.mark.parametrize("ref", [[], ["--ref", "develop"]], ids=["pinned", "branch"])
@pytest.mark.parametrize("sha", ["", "a" * 7, "a" * 39, "a" * 41, "g" * 40], ids=["empty", "short", "39", "41", "not-hex"])
def test_a_ref_that_resolves_to_no_full_commit_id_is_a_refusal(producer, capsys, sha, ref):
    producer.sha = sha
    assert tool.run(["--copies", str(producer.copies), *ref]) == 2
    assert "did not resolve to a commit" in capsys.readouterr().err
    assert not [p for p in producer.asked if "/contents/" in p], "a source was read at that id"


@pytest.mark.parametrize("copy", tool.COPIES, ids=lambda c: c.file)
def test_a_source_that_is_a_symlink_is_a_refusal(copy, tmp_path, capsys):
    """The link leads to the very same bytes, so only its being a link differs."""
    trees = fx.producer_tree(tmp_path / "p")
    copies = fx.rendered_copies(tool, trees, tmp_path / "c")
    argv = ["--copies", str(copies), "--only", copy.file, *fx.tree_args(trees)]
    assert tool.run(argv) == 0
    source = trees[copy.repo] / copy.paths[-1]
    source.symlink_to(source.rename(tmp_path / "elsewhere"))
    assert source.is_file()
    assert tool.run(argv) == 2
    assert f"{copy.repo}:{copy.paths[-1]} is not a file in the checkout" in capsys.readouterr().err


@pytest.mark.parametrize("copy, path", [(c, p) for c in tool.COPIES for p in c.paths], ids=lambda v: getattr(v, "file", v))
def test_a_source_that_is_not_the_blob_the_copy_pins_is_drift(producer, capsys, copy, path):
    """One newline more: the contract fields still agree, and only the blob differs."""
    source = producer.trees[copy.repo] / path
    source.write_bytes(source.read_bytes() + b"\n")
    assert tool.run(["--copies", str(producer.copies), "--only", copy.file]) == 1
    err = capsys.readouterr().err.splitlines()
    assert err == [f"DRIFT: {copy.file}: {path} at the pinned commit is not the blob it pins"]


# ── where the checks run ───────────────────────────────────────────────────


def test_the_required_check_runs_this_file_whatever_the_step_before_it_did():
    job = wf.job_block(CI.read_text(encoding="utf-8"), "category-contract")
    step = next((s for s in wf.steps(job) if "pytest tests/test_contract_copies_held.py" in s), None)
    assert step is not None, "category-contract does not run tests/test_contract_copies_held.py"
    assert "if: ${{ !cancelled() }}" in step


def _drift() -> str:
    return wf.strip_comments(DRIFT.read_text(encoding="utf-8"))


def test_the_drift_run_pairs_each_branch_with_the_producers_same_branch():
    text = _drift()
    assert re.search(r"branch: \[(.*)\]", text).group(1).split(", ") == list(tool.BRANCHES)
    assert 'git archive "origin/$BRANCH" tests/contracts' in text
    assert re.search(r"(?m)^  (pull_request|pull_request_target|push):", text) is None


@pytest.mark.parametrize("repo", sorted({c.repo for c in tool.COPIES}))
def test_the_drift_run_checks_out_every_source_of_every_copy(repo):
    steps = [s for s in wf.steps(wf.job_block(_drift(), "drift")) if f"/{repo}\n" in s and "repository:" in s]
    assert len(steps) == 1, f"no single checkout of {repo}"
    step = steps[0]
    assert "ref: ${{ matrix.branch }}" in step
    assert f"path: _producer/{repo}" in step
    assert "persist-credentials: false" in step
    for copy in (c for c in tool.COPIES if c.repo == repo):
        for p in copy.paths:
            assert f"            /{p}\n" in step, f"{copy.file}'s source {p} is not checked out"
    assert f"--tree {repo}=_producer/{repo}" in _drift()
    token = next(s for s in wf.steps(wf.job_block(_drift(), "drift")) if "create-github-app-token" in s)
    assert f"            {repo}\n" in token, f"the token cannot read {repo}"


def _step_heads(job: str) -> list[str]:
    """The first line of each step, as written but for an action's pinned version."""
    lines = wf.strip_comments(job).splitlines()
    assert lines.count("    steps:") == 1, "expected one block-form `steps:`"
    heads = []
    for line in lines[lines.index("    steps:") + 1 :]:
        if re.match(r" {0,4}\S", line):
            break
        if re.match(r" {6}\S", line):
            heads.append(re.sub(r"@[0-9a-f]{40}.*", "", line.strip()))
    return heads


DRIFT_STEPS = [
    "- uses: actions/checkout",
    "- name: Mint a producer-read token",
    "- name: Check out the backend's sources",
    "- name: Check out the engine's sources",
    "- name: Check out the SDK's sources",
    "- name: Assert this branch's copies match the producer's branch",
]


def test_the_drift_check_runs_isolated_and_no_other_step_runs():
    """``-I`` keeps the environment and the current folder off the import path."""
    job = wf.job_block(_drift(), "drift")
    assert _step_heads(job) == DRIFT_STEPS
    assert wf.untrusted_runs(job) == ["python3 -I tools/contract_copies.py --copies"]


@pytest.mark.parametrize("head", ["- run: bash x.sh", "- run: node x.js", "- name: Extra", "- uses: ./local", "-"])
def test_a_step_added_to_the_drift_job_is_seen(head):
    job = wf.job_block(_drift(), "drift")
    added = wf.mutate(job, "    steps:\n", f"    steps:\n      {head}\n        shell: bash\n")
    assert _step_heads(added) == [head, *DRIFT_STEPS]


def test_the_drift_log_never_asks_for_producer_values():
    assert "--show" not in _drift()
    assert wf.publishers(wf.job_block(_drift(), "drift")) == []

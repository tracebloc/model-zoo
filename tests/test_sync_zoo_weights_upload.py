"""``tools/sync_zoo_weights.py`` sends and fetches only what the manifest records.

The store is a stub ``aws`` that logs each call; nothing leaves the runner."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys

import pytest

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "sync_zoo_weights.py"


@pytest.fixture
def sync(tmp_path):
    """Runs the tool on a staging folder of two dumps; ``sync.calls()`` is what
    reached the store."""
    staging = tmp_path / "staging"
    entries = {}
    for name in ("a_net", "b_net"):
        (staging / name).mkdir(parents=True)
        dump = staging / name / f"{name}_weights.pkl"
        dump.write_bytes(name.encode())
        entries[name] = {
            "file": dump.name,
            "sha256": hashlib.sha256(name.encode()).hexdigest(),
            "size_bytes": len(name),
        }
    # Written here, not by `manifest`, which imports torch to record its version.
    (staging / "manifest.json").write_text(json.dumps({"schema": 2, "entries": entries}))
    aws = tmp_path / "bin" / "aws"
    aws.parent.mkdir()
    aws.write_text('#!/bin/sh\necho "$@" >> "$AWS_CALLS"\n')
    aws.chmod(0o755)
    log = tmp_path / "calls"

    def run(*command):
        return subprocess.run(
            [sys.executable, str(TOOL), "--staging", str(staging), *command],
            capture_output=True,
            text=True,
            check=False,
            env={
                **os.environ,
                "PATH": f"{aws.parent}{os.pathsep}{os.environ['PATH']}",
                "AWS_CALLS": str(log),
                "TRACEBLOC_ZOO_WEIGHTS_URI": "s3://test-bucket/zoo-weights",
            },
        )

    run.staging = staging
    run.aws = aws
    run.calls = lambda: log.read_text().splitlines() if log.exists() else []
    return run


def test_matching_dumps_are_sent_and_the_manifest_last(sync):
    out = sync("upload")
    assert out.returncode == 0, out.stderr
    sent = [line.split()[2] for line in sync.calls()]
    assert [pathlib.Path(p).name for p in sent] == [
        "a_net_weights.pkl", "b_net_weights.pkl", "manifest.json",
    ]


# The last entry is the one broken: the earlier ones must not go out before it is read.
def test_nothing_is_sent_when_a_dump_changed_after_the_manifest(sync):
    (sync.staging / "b_net" / "b_net_weights.pkl").write_bytes(b"other")
    out = sync("upload")
    assert out.returncode == 1
    assert "MISMATCH b_net" in out.stdout and "nothing uploaded: 1" in out.stderr
    assert sync.calls() == []


def test_nothing_is_sent_when_a_dump_is_missing(sync):
    (sync.staging / "b_net" / "b_net_weights.pkl").unlink()
    out = sync("upload")
    assert out.returncode == 1
    assert "MISSING  b_net" in out.stdout and "nothing uploaded: 1" in out.stderr
    assert sync.calls() == []


def test_a_failed_store_command_stops_the_upload(sync):
    sync.aws.write_text(sync.aws.read_text() + "exit 1\n")
    out = sync("upload")
    assert out.returncode == 1
    assert "aws command failed (1)" in out.stderr
    assert "uploaded" not in out.stdout
    assert len(sync.calls()) == 1, "the upload went on after the first failure"


NOT_BARE = ["../x", "/tmp/x", "sub/x", "sub\\x", "..", ".", "", None]


def _tool():
    spec = importlib.util.spec_from_file_location("sync_zoo_weights", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _refused(sync, field: str, name, *command):
    """Writes ``name`` into the last entry and runs ``command``, which must stop
    on it before the store is asked for anything."""
    path = sync.staging / "manifest.json"
    manifest = json.loads(path.read_text())
    entry = manifest["entries"].pop("b_net")
    if field == "file":
        entry["file"], template = name, "b_net"
    else:
        template = name
    manifest["entries"][template] = entry
    path.write_text(json.dumps(manifest))
    out = sync(*(template if arg == "TEMPLATE" else arg for arg in command))
    assert out.returncode == 1, out.stdout
    assert "not a bare name" in out.stderr and repr(name) in out.stderr
    assert sync.calls() == []


COMMANDS = [("verify",), ("upload",), ("fetch-all",), ("fetch", "TEMPLATE")]


@pytest.mark.parametrize("command", COMMANDS, ids=lambda command: command[0])
@pytest.mark.parametrize("name", NOT_BARE)
def test_a_file_that_is_not_a_bare_name_is_refused(sync, command, name):
    _refused(sync, "file", name, *command)


# JSON object keys are always strings, so a template name cannot be null.
@pytest.mark.parametrize("command", COMMANDS, ids=lambda command: command[0])
@pytest.mark.parametrize("name", [name for name in NOT_BARE if name is not None])
def test_a_template_name_that_is_not_a_bare_name_is_refused(sync, command, name):
    _refused(sync, "template", name, *command)


def test_a_retired_entry_that_records_no_file_is_still_accepted(sync):
    path = sync.staging / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["entries"]["old_net"] = {"status": "retired"}
    path.write_text(json.dumps(manifest))
    assert set(_tool()._load_manifest(str(sync.staging))["entries"]) == {
        "a_net", "b_net", "old_net",
    }


def test_every_name_the_zoo_files_a_dump_under_is_accepted(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOL.parent))
    import seed_index

    stems = list(seed_index.build_index(TOOL.parents[1]))
    names = [
        prefix + stem for prefix in ("", *seed_index.DUMP_DIR_CATEGORY_PREFIXES) for stem in stems
    ]
    tool = _tool()
    assert len(stems) > 50
    assert [n for n in names if not tool._is_bare_name(n)] == []
    assert [n for n in names if not tool._is_bare_name(f"{n}_weights.pkl")] == []

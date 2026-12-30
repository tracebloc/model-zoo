"""``tools/sync_zoo_weights.py upload`` sends only what the manifest records.

The store is a stub ``aws`` that logs each call; nothing leaves the runner."""

from __future__ import annotations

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
    for name in ("a_net", "b_net"):
        (staging / name).mkdir(parents=True)
        (staging / name / f"{name}_weights.pkl").write_bytes(name.encode())
    aws = tmp_path / "bin" / "aws"
    aws.parent.mkdir()
    aws.write_text('#!/bin/sh\necho "$@" >> "$AWS_CALLS"\n')
    aws.chmod(0o755)
    log = tmp_path / "calls"

    def run(command):
        return subprocess.run(
            [sys.executable, str(TOOL), "--staging", str(staging), command],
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
    run.calls = lambda: log.read_text().splitlines() if log.exists() else []
    assert run("manifest").returncode == 0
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

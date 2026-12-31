# mutates: tools/sync_zoo_weights.py
"""Mutation rows for ``tools/sync_zoo_weights.py``.

The store is a folder: an ``aws`` on PATH copies files into and out of it, so nothing
leaves the machine. Each row starts from two staged weight files that verify, upload and
come back whole, makes one change, and asserts the exact refusal and what was left behind.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Named by its repo-relative path: the mutation-coverage gate reads the literal path.
TOOL = "tools/sync_zoo_weights.py"

AWS = """\
#!/bin/sh
[ "$1 $2" = "s3 cp" ] || exit 9
path() { case "$1" in s3://*) echo "$STORE/${1#s3://}" ;; *) echo "$1" ;; esac; }
to=$(path "$4")
mkdir -p "$(dirname "$to")" && cp "$(path "$3")" "$to"
"""


class Sync:
    """A staging folder, a store, a destination, and the tool's commands."""

    def __init__(self, root, monkeypatch, capsys):
        self.monkeypatch, self.capsys = monkeypatch, capsys
        self.staging, self.store, self.dest = (root / n for n in ("staged", "store", "dest"))
        self.manifest = self.staging / "manifest.json"
        aws = root / "bin/aws"
        aws.parent.mkdir()
        aws.write_text(AWS)
        aws.chmod(0o755)
        monkeypatch.setenv("PATH", f"{aws.parent}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("STORE", str(self.store))
        monkeypatch.chdir(root)  # a fetch without --dest writes to the working directory
        monkeypatch.setenv("TRACEBLOC_ZOO_WEIGHTS_URI", "s3://zoo-weights")
        spec = importlib.util.spec_from_file_location("sync_zoo_weights_rows_tool", ROOT / TOOL)
        self.tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.tool)

    def staged(self, name):
        return self.staging / name / f"{name}_weights.pkl"

    def stored(self):
        """Every weight file in the store."""
        return sorted(self.store.rglob("*_weights.pkl"))

    def entries(self):
        return json.loads(self.manifest.read_text())["entries"]

    def edit(self, change):
        """``change`` the manifest's entries, in staging."""
        document = json.loads(self.manifest.read_text())
        change(document["entries"])
        assert document != json.loads(self.manifest.read_text())
        self.manifest.write_text(json.dumps(document))

    def run(self, *args):
        """What the tool exits with (None is success), and what it printed."""
        self.monkeypatch.setattr(
            sys, "argv", [TOOL, "--staging", str(self.staging), *map(str, args)]
        )
        self.capsys.readouterr()
        try:
            status = self.tool.main()
        except SystemExit as refusal:
            status = refusal.code
        return status, self.capsys.readouterr().out.splitlines()

    def fetch_all(self):
        return self.run("fetch-all", "--dest", self.dest)

    def fetched(self):
        return sorted(path.name for path in self.dest.glob("*")) if self.dest.exists() else []


@pytest.fixture
def sync(tmp_path, monkeypatch, capsys):
    sync = Sync(tmp_path, monkeypatch, capsys)
    for name in ("bert", "net"):
        sync.staged(name).parent.mkdir(parents=True)
        sync.staged(name).write_bytes(f"weights of {name}".encode())
    assert sync.run("manifest")[0] is None
    assert sync.run("verify") == (0, ["OK       bert", "OK       net"])
    assert sync.run("upload")[0] is None
    assert len(sync.stored()) == 2
    assert sync.fetch_all()[0] is None
    assert sync.fetched() == ["bert_weights.pkl", "net_weights.pkl"]
    assert (sync.dest / "net_weights.pkl").read_bytes() == b"weights of net"
    for path in sync.dest.iterdir():
        path.unlink()
    return sync


def test_row_a_changed_file_is_not_uploaded(sync):
    before = [path.read_bytes() for path in sync.stored()]
    sync.staged("net").write_bytes(b"other")
    assert sync.run("verify") == (1, ["OK       bert", "MISMATCH net"])
    status, out = sync.run("upload")
    assert status == (
        "nothing uploaded: 1 staged dump(s) are missing or differ from manifest.json; "
        "rebuild it with `manifest`, or restore the files"
    )
    assert out == ["OK       bert", "MISMATCH net"]
    assert [path.read_bytes() for path in sync.stored()] == before


def test_row_a_missing_file_is_not_uploaded(sync):
    sync.staged("bert").unlink()
    assert sync.run("verify") == (1, ["MISSING  bert", "OK       net"])
    status, _ = sync.run("upload")
    assert status.startswith("nothing uploaded: 1 staged dump(s) are missing or differ")


def test_row_a_changed_file_in_the_store_is_not_kept(sync):
    (stored,) = [path for path in sync.stored() if path.name == "net_weights.pkl"]
    stored.write_bytes(b"other")
    for command in (("fetch", "net"), ("fetch-all",)):
        status, _ = sync.run(*command, "--dest", sync.dest)
        assert status.startswith("sha256 mismatch for net: got ")
        assert status.endswith(f"removed {sync.dest / 'net_weights.pkl'}")
        assert "net_weights.pkl" not in sync.fetched()


def test_row_a_file_the_store_does_not_have_stops_the_fetch(sync):
    (stored,) = [path for path in sync.stored() if path.name == "bert_weights.pkl"]
    stored.unlink()
    status, _ = sync.fetch_all()
    assert status.startswith("aws command failed (1): aws s3 cp s3://zoo-weights/bert/")
    assert sync.fetched() == []


@pytest.mark.parametrize("command", ["verify", "upload", "fetch", "fetch-all"])
@pytest.mark.parametrize("name", ["../net", "a/net", "a\\net", "..", ""])
def test_row_an_entry_whose_name_is_a_path_is_refused(sync, command, name):
    sync.edit(lambda entries: entries.update({name: entries.pop("net")}))
    args = ("bert",) if command == "fetch" else ()
    status, out = sync.run(command, *args)
    assert (status, out) == (f"manifest entry {name!r}: the template name is not a bare name", [])


@pytest.mark.parametrize("file", ["../net_weights.pkl", "/net_weights.pkl", "", None])
def test_row_an_entry_whose_file_is_a_path_is_refused(sync, file):
    sync.edit(lambda entries: entries["net"].update(file=file))
    status, out = sync.fetch_all()
    assert (status, out) == (f"manifest entry 'net': file {file!r} is not a bare name", [])
    assert sync.fetched() == []


def test_row_a_retirement_with_a_misspelt_status_is_refused(sync):
    sync.edit(lambda entries: entries["net"].update(status="retired"))
    status, out = sync.fetch_all()
    assert status is None and sync.fetched() == ["bert_weights.pkl"]
    assert out[0].startswith("NOT FETCHED: 1 retired entr(ies)") and out[0].endswith(": net")
    sync.edit(lambda entries: entries["net"].update(status="retried"))
    assert sync.fetch_all() == (
        "manifest entry 'net' declares status 'retried'; the only status defined is 'retired' "
        "(absent means live)",
        [],
    )


def test_row_a_manifest_of_retired_entries_only_is_refused(sync):
    sync.edit(lambda entries: [entry.update(status="retired") for entry in entries.values()])
    status, _ = sync.fetch_all()
    assert status.startswith(f"manifest at {sync.manifest} declares no LIVE entries (2 retired)")


def test_row_a_manifest_with_no_entry_is_refused(sync):
    sync.edit(dict.clear)
    status, _ = sync.fetch_all()
    assert status.startswith(f"manifest at {sync.manifest} declares no 'entries'")


def test_row_a_template_the_manifest_does_not_name_is_refused(sync):
    sync.edit(lambda entries: entries.pop("net"))
    status, _ = sync.run("fetch", "net", "--dest", sync.dest)
    assert status == "unknown template 'net' — not in manifest"
    assert sync.fetched() == []


def test_row_a_missing_manifest_is_refused(sync):
    sync.manifest.unlink()
    assert sync.run("verify")[0] == f"no manifest at {sync.manifest} — run `manifest` first"


def test_row_a_store_that_is_not_set_is_refused(sync, monkeypatch):
    monkeypatch.delenv("TRACEBLOC_ZOO_WEIGHTS_URI")
    for command in ("upload", "fetch-all"):
        assert sync.run(command)[0].startswith("TRACEBLOC_ZOO_WEIGHTS_URI is not set.")

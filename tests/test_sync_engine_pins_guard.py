# mutates: tools/sync_engine_pins.py
"""tools/sync_engine_pins.py against a synthetic engine and a scratch copy of this repo.

The engine fixture is the drift guard's own (`_write_engine_pin`): the real lock names,
the CPU/GPU local versions, one public version per package. The scratch repo carries the REAL mirrors, so the
packages vendored are the ones this repo compares. The `test_row_*` tests are mutation rows,
run weekly (.github/mutation-coverage.yml); the rest run on every pull request.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_engine_pins as sync  # noqa: E402
from test_engine_pin_drift_guard import _exact_pins, _write_engine_pin  # noqa: E402

PIN = "a" * 40


def _mirror_pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for mirror in sync.MIRRORS:
        pins.update(_exact_pins((REPO_ROOT / mirror).read_text()))
    return pins


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for rel in sync.MIRRORS:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / rel, root / rel)
    (root / sync.PIN_FILE).write_text(f"# the pin\n{PIN}\n")
    return root


@pytest.fixture
def engine(tmp_path: Path) -> Path:
    root = tmp_path / "engine"
    _write_engine_pin(root, _mirror_pins())
    return root


def _run(repo: Path, *args: str) -> int:
    return sync.main(list(args), root=repo)


def test_print_pin_prints_the_sha_alone(repo, capsys):
    assert _run(repo, "--print-pin") == 0
    assert capsys.readouterr().out == PIN + "\n"


def test_write_then_check_agrees(repo, engine):
    assert _run(repo, "--engine-root", str(engine)) == 0
    text = (repo / sync.COPY).read_text()
    assert _exact_pins(text) == _mirror_pins()
    assert _run(repo, "--check", "--engine-root", str(engine)) == 0


def test_the_write_is_byte_deterministic(repo, engine):
    _run(repo, "--engine-root", str(engine))
    first = (repo / sync.COPY).read_bytes()
    _run(repo, "--engine-root", str(engine))
    assert (repo / sync.COPY).read_bytes() == first


def test_a_moved_pin_with_equal_engine_pins_leaves_the_copy_byte_identical(repo, engine):
    assert _run(repo, "--engine-root", str(engine)) == 0
    first = (repo / sync.COPY).read_bytes()
    (repo / sync.PIN_FILE).write_text(f"# the pin\n{'b' * 40}\n")
    assert sync.read_pin(repo) == "b" * 40
    assert _run(repo, "--engine-root", str(engine)) == 0
    assert (repo / sync.COPY).read_bytes() == first


def test_a_package_no_mirror_lists_is_not_vendored(repo, tmp_path):
    engine = tmp_path / "engine2"
    _write_engine_pin(engine, {**_mirror_pins(), "zzz-unrelated": "9.9.9"})
    assert _run(repo, "--engine-root", str(engine)) == 0
    assert "zzz-unrelated" not in (repo / sync.COPY).read_text()


def test_fetch_lists_each_glob_directory_at_the_pin_and_fetches_only_matches(tmp_path, monkeypatch):
    calls = []

    def fake_get(url, token, raw):
        calls.append((url, raw))
        assert token == "tok"
        if url.endswith(f"/contents/locks?ref={PIN}"):
            return json.dumps([{"type": "file", "name": "cv-gpu.txt"},
                               {"type": "file", "name": "README.md"},
                               {"type": "dir", "name": "sub"}]).encode()
        return b"torch==1.0.0\n"

    monkeypatch.setattr(sync, "_get", fake_get)
    sync.fetch_engine(PIN, tmp_path, "tok")
    fetched = sorted(u.split("/contents/")[1] for u, raw in calls if raw)
    assert fetched == [f"locks/cv-gpu.txt?ref={PIN}"]
    assert (tmp_path / "locks" / "cv-gpu.txt").read_text() == "torch==1.0.0\n"


def test_an_empty_token_cannot_tell(repo, monkeypatch, capsys):
    monkeypatch.delenv(sync.TOKEN_ENV, raising=False)
    assert _run(repo, "--check") == 2
    assert "cannot tell" in capsys.readouterr().err


# --- mutation rows (weekly) ----------------------------------------------------------------------

def test_row_an_engine_torch_bump_makes_the_copy_stale_and_the_write_moves_it(repo, engine, tmp_path):
    assert _run(repo, "--engine-root", str(engine)) == 0
    assert _run(repo, "--check", "--engine-root", str(engine)) == 0
    bumped = tmp_path / "bumped"
    pins = _mirror_pins()
    pins["torch"] = "99.0.0"
    _write_engine_pin(bumped, pins)
    assert "torch==99.0.0" in (bumped / "locks" / "torch-cpu.txt").read_text()
    assert _run(repo, "--check", "--engine-root", str(bumped)) == 1
    assert _run(repo, "--engine-root", str(bumped)) == 0
    assert "torch==99.0.0" in (repo / sync.COPY).read_text()


def test_row_engine_locks_that_disagree_cannot_tell(repo, engine, capsys):
    assert _run(repo, "--check", "--engine-root", str(engine)) in (0, 1)
    req = engine / "locks" / "cv-gpu.txt"
    req.write_text(req.read_text().replace("torch==", "torch==0.0.1-", 1))
    assert "torch==0.0.1-" in req.read_text()
    assert _run(repo, "--engine-root", str(engine)) == 2
    assert "cannot tell" in capsys.readouterr().err


def test_row_a_pin_file_with_two_shas_cannot_tell(repo, capsys):
    assert _run(repo, "--print-pin") == 0
    (repo / sync.PIN_FILE).write_text(f"{PIN}\n{'b' * 40}\n")
    assert _run(repo, "--print-pin") == 2
    assert "exactly one 40-hex commit line, found 2" in capsys.readouterr().err


def test_row_a_hand_edited_copy_is_stale(repo, engine):
    assert _run(repo, "--engine-root", str(engine)) == 0
    assert _run(repo, "--check", "--engine-root", str(engine)) == 0
    copy = repo / sync.COPY
    copy.write_text(copy.read_text() + "extra==1.0\n")
    assert "extra==1.0" in copy.read_text()
    assert _run(repo, "--check", "--engine-root", str(engine)) == 1


def test_row_an_engine_without_locks_cannot_tell(repo, engine, capsys):
    assert _run(repo, "--check", "--engine-root", str(engine)) == 1  # no copy written yet: stale
    for f in engine.glob("locks/*.txt"):
        f.unlink()
    assert not list(engine.glob("locks/*.txt"))
    assert _run(repo, "--check", "--engine-root", str(engine)) == 2
    assert "matched NO file" in capsys.readouterr().err

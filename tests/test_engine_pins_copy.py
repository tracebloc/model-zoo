"""Both engine-stack mirrors must equal tools/engine-pins.txt, the engine's pins at ONE commit.

`tools/engine-pins.txt` is tracebloc-engine's exact pins at the commit `tools/engine-pins.ref`
names, written by tools/sync_engine_pins.py and moved by a scheduled bot pull request when
the engine's bytes change. This test is offline: it reads no engine file, so it is stable on
every pull request, and red on exactly one, the bot's pin PR that carries an engine bump,
until the mirrors (and the dumps) adopt it there.

No PyYAML, no torch: this runs in every CI framework env.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import sync_engine_pins as sync  # noqa: E402

_EXACT = re.compile(r"^([A-Za-z0-9._-]+)==([^\s#]+)")


def _pins(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _EXACT.match(line.strip())
        if m and not line.lstrip().startswith("#"):
            out[m.group(1).lower()] = m.group(2)
    return out


def test_the_pin_file_names_one_engine_commit():
    assert re.fullmatch(r"[0-9a-f]{40}", sync.read_pin())


def test_the_copy_is_what_the_tool_writes_for_its_pins():
    """A line the tool would not write, a commit included, is a change the bump would open a PR for."""
    copy = REPO_ROOT / sync.COPY
    assert copy.read_text(encoding="utf-8") == sync.render(_pins(copy)), f"re-run tools/sync_engine_pins.py for {sync.COPY}"


def test_the_copy_is_not_empty():
    assert _pins(REPO_ROOT / sync.COPY), f"{sync.COPY} pins nothing, so it would agree with any mirror"


def test_EVERY_DUMP_INVALIDATING_PIN_IS_STILL_IN_EVERY_MIRROR():
    """Deleting a mirror's line must not pass: the loop below only walks lines a mirror still has."""
    copy = _pins(REPO_ROOT / sync.COPY)
    problems = []
    for mirror in sync.MIRRORS:
        have = _pins(REPO_ROOT / mirror)
        problems += [f"{mirror}: no exact pin for {pkg}" for pkg in sorted(sync._REQUIRED_PINS)
                     if pkg in copy and pkg not in have]
    assert not problems, "\n  ".join(["a mirror dropped a pin the engine holds at the pinned commit:", *problems])


def test_EVERY_MIRROR_PIN_EQUALS_THE_ENGINE_AT_THE_PIN():
    copy = _pins(REPO_ROOT / sync.COPY)
    problems = []
    for mirror in sync.MIRRORS:
        for pkg, ver in sorted(_pins(REPO_ROOT / mirror).items()):
            if pkg not in copy:
                problems.append(f"{mirror}: {pkg}=={ver}, which the engine does not pin exactly at the pin")
            elif copy[pkg] != ver:
                problems.append(f"{mirror}: {pkg}=={ver}, the engine pins {pkg}=={copy[pkg]}")
    assert not problems, (
        "the engine-stack mirrors disagree with tracebloc-engine at the pinned commit "
        f"({sync.COPY}). On the engine-pins bump PR, move the mirrors to the engine's versions "
        "and regenerate the weight dumps; anywhere else, re-run tools/sync_engine_pins.py:\n  "
        + "\n  ".join(problems)
    )

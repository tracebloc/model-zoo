#!/usr/bin/env python3
"""Vendor the engine's exact pins, at ONE pinned engine commit, into tools/engine-pins.txt.

    tools/sync_engine_pins.py --print-pin   the pinned engine commit (tools/engine-pins.ref)
    tools/sync_engine_pins.py               re-write tools/engine-pins.txt from the engine at that commit
    tools/sync_engine_pins.py --check       does tools/engine-pins.txt equal the engine at that commit?

WHY A PINNED COPY. This repo's two engine-stack mirrors (`tools/requirements-engine-pin.txt`
and `.github/requirements/pytorch.txt`) must equal the engine's pins, and
`verify-dumps-engine-pin.yml` checks them against the engine's LIVE branch. That catches a
skew, but nothing opens the change that fixes it: an engine torch bump only turns that
check red. This copy is the engine's side of the comparison at one commit, held offline by
tests/test_engine_pins_copy.py, and a scheduled bot run in a private repo moves the commit
(`tools/engine-pins.ref`) and re-writes this copy in ONE pull request here when the bytes
change. That pull request is where the mirrors, and the weight dumps, adopt the engine's
bump: its offline test is red until they do.

WHAT IS VENDORED. The engine's pin is read exactly as check_engine_pin_drift.py reads it
(its `locks/*.txt`, public versions, refusing locks that disagree: one definition, imported),
and only the packages that rule compares are kept: every exact pin either mirror carries,
plus the dump-invalidating ones. A package no mirror lists cannot change a verdict here.

READING THE ENGINE. The engine is private. With `--engine-root DIR` the files are read from
a local checkout (by hand). Otherwise they are fetched at the pinned commit through the
GitHub API with the token in ENGINE_TOKEN, and only the files the globs match.

Exit codes: 0 done / the copy is current; 1 (`--check`) the copy differs; 2 could not tell.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_engine_pin_drift as drift  # noqa: E402
from open_url import open_url  # noqa: E402
from verify_dumps_against_engine_pin import _PROVENANCE_KEYS as _REQUIRED_PINS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PIN_FILE = "tools/engine-pins.ref"
COPY = "tools/engine-pins.txt"
MIRRORS = ("tools/requirements-engine-pin.txt", ".github/requirements/pytorch.txt")
ENGINE_REPO = "tracebloc/tracebloc-engine"
TOKEN_ENV = "ENGINE_TOKEN"
_SHA = re.compile(r"[0-9a-f]{40}")
API = "https://api.github.com"


class SyncError(Exception):
    """This tool could not establish the engine's pins: exit 2."""


def read_pin(root: Path = ROOT) -> str:
    """The one line of the pin file that is a 40-hex sha alone; comments are ignored."""
    try:
        lines = (root / PIN_FILE).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise SyncError(f"{PIN_FILE} cannot be read ({exc.strerror})") from exc
    shas = [ln.strip() for ln in lines if _SHA.fullmatch(ln.strip())]
    if len(shas) != 1:
        raise SyncError(f"{PIN_FILE} must hold exactly one 40-hex commit line, found {len(shas)}")
    return shas[0]


def _get(url: str, token: str, raw: bool) -> bytes:
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github.raw" if raw else "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    })
    try:
        with open_url(req, timeout=60) as resp:
            return resp.read()
    except OSError as exc:
        # The URL names the engine path only; the token is in a header and never printed.
        raise SyncError(f"reading {url.split('?')[0]} failed ({exc})") from exc


def fetch_engine(pin: str, dest: Path, token: str) -> None:
    """Write into `dest` every engine file at `pin` that the drift tool's globs can match:
    each glob's directory is listed at `pin`, and each match is fetched raw."""
    if not token:
        raise SyncError(f"{TOKEN_ENV} is empty: the engine is private and cannot be read without it")
    for pattern in drift._ENGINE_SOURCE_GLOBS:
        parent, _, name_glob = pattern.rpartition("/")
        listing = json.loads(_get(f"{API}/repos/{ENGINE_REPO}/contents/{parent}?ref={pin}", token, raw=False))
        if not isinstance(listing, list):
            raise SyncError(f"the engine's {parent or 'root'} at {pin[:12]} did not list as a directory")
        for entry in listing:
            if entry.get("type") != "file" or not Path(entry.get("name", "")).match(name_glob):
                continue
            rel = f"{parent}/{entry['name']}" if parent else entry["name"]
            out = dest / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(_get(f"{API}/repos/{ENGINE_REPO}/contents/{rel}?ref={pin}", token, raw=True))


def engine_pins(engine_root: Path, root: Path = ROOT) -> dict[str, str]:
    """The engine's exact pins of the packages the drift guard compares, read the drift
    tool's way: its locks, public versions, a disagreement between locks refused."""
    relevant: set[str] = {drift._norm(p) for p in _REQUIRED_PINS}
    for mirror in MIRRORS:
        try:
            relevant |= set(drift._exact_pins(root / mirror))
        except OSError as exc:
            raise SyncError(f"{mirror} cannot be read ({exc.strerror})") from exc
    try:
        seen = drift.lock_versions(drift.read_locks(engine_root), relevant)
    except drift.EnginePinError as exc:
        raise SyncError(str(exc)) from exc
    pins: dict[str, str] = {}
    for pkg, versions in sorted(seen.items()):
        if len(versions) > 1:
            raise SyncError(
                f"the engine's locks disagree on the public version of {pkg}: "
                + "; ".join(f"{v} in {', '.join(files)}" for v, files in sorted(versions.items()))
            )
        (pins[pkg],) = versions
    return pins


def render(pins: dict[str, str]) -> str:
    """The copy's text. It never names the commit: the bump opens a pull request when these
    bytes change, and a commit in them would change them on every engine merge."""
    head = [
        "# GENERATED by tools/sync_engine_pins.py -- do not edit by hand.",
        "# tracebloc-engine's exact pins at the commit tools/engine-pins.ref names,",
        "# for the packages this repo's engine-stack mirrors carry (and the dump-invalidating ones).",
        "# tests/test_engine_pins_copy.py holds both mirrors to these lines.",
    ]
    return "\n".join([*head, *(f"{pkg}=={ver}" for pkg, ver in sorted(pins.items()))]) + "\n"


def _rendered(args, root: Path) -> str:
    pin = read_pin(root)
    if args.engine_root:
        return render(engine_pins(Path(args.engine_root), root))
    with tempfile.TemporaryDirectory() as tmp:
        fetch_engine(pin, Path(tmp), os.environ.get(TOKEN_ENV, ""))
        return render(engine_pins(Path(tmp), root))


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--print-pin", action="store_true", help="print the pinned engine commit")
    mode.add_argument("--check", action="store_true", help="exit 1 when the copy differs from the engine at the pin")
    parser.add_argument("--engine-root", help="read the engine from this local checkout (at the pin) instead of the API")
    args = parser.parse_args(argv)
    try:
        if args.print_pin:
            print(read_pin(root))
            return 0
        text = _rendered(args, root)
    except SyncError as exc:
        print(f"sync_engine_pins: cannot tell: {exc}", file=sys.stderr)
        return 2
    path = root / COPY
    if args.check:
        current = path.read_text(encoding="utf-8") if path.is_file() else ""
        if current != text:
            print(f"{COPY} differs from tracebloc-engine at the pin; run tools/sync_engine_pins.py", file=sys.stderr)
            return 1
        print(f"{COPY} is current")
        return 0
    path.write_text(text, encoding="utf-8")
    print(f"wrote {COPY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

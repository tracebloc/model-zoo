#!/usr/bin/env python3
"""Assert one mirror of the engine's pin still equals the engine's live pin.

The engine (tracebloc-engine) is the single source of truth for the
versions a weight dump must be built and verified against. A mirror lets
prep-runners and CI install one file, but a mirror that drifts from the engine
silently reintroduces exactly the skew (internal ref) was about. So the CI gate
runs this check: every exact (``pkg==ver``) line in the mirror must match the
engine's pin, or the job goes red until the mirror (and then the dumps) are
regenerated.

THE ENGINE'S PIN IS ITS LOCKS, `locks/*.txt` (internal ref). Every base image
installs ``pip install --require-hashes --no-deps -r /mnt/locks/<family>.txt``,
so the lock files are what the images really contain; the Dockerfiles and the
``use_cases/requirements*.txt`` the locks are cut from are not read. (This tool
used to derive the pin from the Dockerfiles' wheel-index and
freeze-as-constraints idioms; when the engine moved to hash-locked installs it
recognised none of them and every run exited 2. The two readings are not kept
side by side: the locks are the only true pin.) The rules:

  * Only the packages a mirror names (and the dump-invalidating required pins)
    are compared; the locks' other entries are ignored.
  * Versions are compared PUBLIC: the local part (``+cpu``, ``+cu132``) is
    stripped on both sides, so ``torch==2.15.0`` in a mirror matches
    ``torch==2.15.0+cpu`` and ``torch==2.15.0+cu132`` in the locks.
  * If the locks disagree among themselves on the public version of a package
    a mirror names, the check FAILS (exit 1) and names the package, the
    versions and the lock files: there is no single pin to hold a mirror to.
  * A package a mirror names that is in no lock FAILS (exit 1) and is named.
  * A lock directory that is missing or empty, a lock that cannot be read, or a
    lock that carries no exact pin at all is exit 2: this gate then does not
    know what the engine pins, and that is never a pass.

THERE IS MORE THAN ONE MIRROR, and this tool takes whichever one it is handed.
`tools/requirements-engine-pin.txt` is the prep/verify environment;
`.github/requirements/pytorch.txt` is the environment ci.yml's required
`test-pytorch` job installs, and it carries the same rule in its own header
("never ahead of them"). The workflow calls this script once per mirror, so
the failure output below names the file it was given rather than assuming the
tools/ copy.

Floors (``pkg>=ver``, e.g. safetensors) are intentionally not exact-pinned by
the engine and are skipped here — the engine comment says the resolver governs
the build.

IT DETECTS A DISAGREEMENT; IT DOES NOT KNOW WHICH SIDE MOVED (internal ref).
Two pins tell you they differ. They carry no history, so they cannot tell you
who changed — and this tool used to assert one anyway, printing *"the engine
moved; regenerate the mirror"* in BOTH directions. Half the time that is the
wrong instruction, and not harmlessly wrong: when the MIRROR is the side that
moved — the normal case, since the ordering rule means the mirror PR is
usually opened before the engine bump lands — following it regenerates the
mirror back DOWN to the engine's older pin, greens the check, and silently
reverts the bump being shipped.

So the report states the disagreement, and the direction comes from evidence
or not at all. `--mirror-at-base` supplies the mirror's own value at the PR's
merge base, which DOES settle it: the mirror changed in this PR => the mirror
moved; unchanged => the engine did. Without it the output names both remedies
and the ordering rule that chooses between them.

Usage:
    python tools/check_engine_pin_drift.py \
        --mirror tools/requirements-engine-pin.txt \
        --engine-root <engine checkout> \
        [--mirror-at-base /tmp/mirror-at-merge-base.txt]

Exit codes: 0 the mirror matches; 1 the mirror and the engine disagree; 2 this
gate could not establish what the engine pins at all.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Single source of truth for which pins are dump-invalidating, shared with the
# verifier so the two tools cannot disagree. tools/ is on sys.path when this is
# run as a script (python tools/check_engine_pin_drift.py); make the import work
# regardless of the invoking cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_dumps_against_engine_pin import (  # noqa: E402
    _PROVENANCE_KEYS as _REQUIRED_PINS,
)

_EXACT = re.compile(r"^([A-Za-z0-9._-]+)==([^\s#]+)")

#: The engine's pin, anchored at its root and the only hand-kept claim left in
#: this file. `Path.glob` does not let a single `*` cross a `/`.
_ENGINE_SOURCE_GLOBS = ("locks/*.txt",)


def _norm(name: str) -> str:
    """PEP 503 name: a mirror's `scikit_learn` is the lock's `scikit-learn`."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _public(version: str) -> str:
    """The public version: the local part (`+cpu`, `+cu132`) removed."""
    return version.split("+", 1)[0]


def _exact_pins_in(text: str) -> dict[str, str]:
    """THE one scanner, for mirrors and locks alike: normalised name -> version
    as written (a lock's `2.15.0+cpu` keeps its local part here)."""
    pins: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _EXACT.match(line)
        if m:
            pins[_norm(m.group(1))] = m.group(2)
    return pins


def _exact_pins(path: Path) -> dict[str, str]:
    return _exact_pins_in(path.read_text())


class EnginePinError(Exception):
    """This gate could not establish what the engine pins. Exit 2, never 1.

    EXIT 2 IS NOT EXIT 1 AND MUST NOT BE FOLDED INTO EITHER BRANCH. 1 is an
    answer: the mirror and the engine disagree. 2 is the absence of one, and
    "could not tell" collapsed into the benign branch is how a gate reports
    agreement it never established.
    """


def read_locks(root: Path) -> dict[str, dict[str, str]]:
    """Every lock file under `root`: relative path -> {package: version as written}.

    A glob that matches nothing is an error, not an empty result: "I read no
    locks and found no disagreement" is the vacuous green this gate exists to
    refuse. So is an unreadable lock and a lock carrying no exact pin (an
    incomplete checkout, a lock in a format this scanner no longer reads).
    """
    locks: dict[str, dict[str, str]] = {}
    for pattern in _ENGINE_SOURCE_GLOBS:
        matched = sorted(p for p in root.glob(pattern) if p.is_file())
        if not matched:
            raise EnginePinError(
                f"the engine-lock glob {pattern!r} matched NO file under "
                f"{root}, so this gate cannot establish what the engine pins. "
                "Either the engine checkout is incomplete or the engine moved "
                "its locks. Refusing: a pin this gate never read is not one it "
                "agrees with."
            )
        for path in matched:
            rel = path.relative_to(root).as_posix()
            try:
                pins = _exact_pins(path)
            except (OSError, UnicodeDecodeError) as exc:
                raise EnginePinError(
                    f"{rel} was read as an engine lock but could not be read "
                    f"({getattr(exc, 'strerror', None) or exc}). Refusing: a "
                    "lock this gate never read cannot disagree with the "
                    "mirror, so continuing without it would report agreement "
                    "it never established."
                ) from exc
            if not pins:
                raise EnginePinError(
                    f"{rel} was read as an engine lock but carries NO exact "
                    "`pkg==ver` pin, so it cannot contribute to the engine's "
                    "side. That is an incomplete checkout or a lock format "
                    "this scanner does not read, and it must not pass as a "
                    "lock that simply happened to agree."
                )
            locks[rel] = pins
    return locks


def lock_versions(
    locks: dict[str, dict[str, str]], relevant: set[str]
) -> dict[str, dict[str, list[str]]]:
    """package -> {public version: [lock files]}, for the relevant packages."""
    seen: dict[str, dict[str, list[str]]] = {}
    for rel, pins in sorted(locks.items()):
        for pkg, ver in pins.items():
            if pkg in relevant:
                seen.setdefault(pkg, {}).setdefault(_public(ver), []).append(rel)
    return seen


#: WHAT TWO PINS CAN AND CANNOT TELL YOU (internal ref). They can tell you
#: the mirror and the engine disagree. They cannot tell you WHICH SIDE MOVED —
#: that is a fact about history, and neither file carries any. So the
#: disagreement is stated without a cause and both remedies are offered,
#: unless `--mirror-at-base` hands over the one piece of evidence that does
#: settle it.
_MIRROR_MOVED = "MIRROR-MOVED"
_ENGINE_MOVED = "ENGINE-MOVED"
_UNKNOWN = "UNKNOWN"

_REMEDIES = {
    _ENGINE_MOVED: (
        "The mirror is UNCHANGED since the merge base, so the ENGINE moved. "
        "Regenerate the mirror AND the dumps built against it."
    ),
    _MIRROR_MOVED: (
        "The mirror CHANGED in this PR, so this PR is the side that moved. Do "
        "NOT regenerate the mirror down to the engine's pin — that would "
        "revert the bump you are shipping. The engine base moves FIRST and "
        "mirrors follow (the ordering rule): land the engine bump, then re-run this."
    ),
    _UNKNOWN: (
        "WHICH SIDE MOVED IS NOT KNOWABLE FROM TWO PINS, so this check does "
        "not guess (internal ref). Both remedies, and the ordering rule that "
        "chooses between them:\n"
        "  * If the ENGINE moved, the mirror is stale: regenerate the mirror "
        "AND the dumps built against it.\n"
        "  * If THIS PR is raising the mirror, the mirror is correct and the "
        "engine is behind: the engine base moves FIRST and mirrors follow "
        "(the ordering rule), so the engine bump must merge before this can go "
        "green. Regenerating the mirror here would revert your bump.\n"
        "  Pass --mirror-at-base <the mirror's content at the merge base> and "
        "this check will derive the direction instead of listing both."
    ),
}


def _direction(pkg: str, mirror_ver: str, base: dict[str, str] | None) -> str:
    """Which side moved, derived from the mirror's own value at the merge base.

    THE ONLY HONEST SOURCE OF A DIRECTION HERE. Mirror changed in this PR =>
    the mirror moved; unchanged => the engine did. A package that is pinned
    now and was NOT pinned at the base also counts as the mirror moving: the
    PR added the pin, so the PR is the change.

    Returns `_UNKNOWN` when no base was supplied, which is the honest answer
    on a schedule/push run where there is no PR and so no merge base.
    """
    if base is None:
        return _UNKNOWN
    was = base.get(pkg)
    return _ENGINE_MOVED if was is not None and _public(was) == _public(mirror_ver) else _MIRROR_MOVED


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mirror", required=True)
    ap.add_argument(
        "--engine-root",
        required=True,
        help="the root of a checked-out engine. The engine's pin is its "
        "`locks/*.txt` (_ENGINE_SOURCE_GLOBS); nothing else of it is read.",
    )
    ap.add_argument(
        "--mirror-at-base",
        default=None,
        help="the SAME mirror's content at this PR's merge base (e.g. "
        "`git show origin/develop:<mirror>`). Optional, and it buys exactly "
        "one thing: a derived direction instead of both remedies. Omit it on "
        "a push/schedule run, where there is no merge base to derive from.",
    )
    args = ap.parse_args()

    mirror = _exact_pins(Path(args.mirror))
    required = {_norm(p) for p in _REQUIRED_PINS}
    relevant = set(mirror) | required

    # THE ENGINE'S SIDE, AND EVERY WAY IT CAN FAIL TO EXIST, IS EXIT 2. Not a
    # traceback and not exit 1: "the engine pins X and the mirror pins Y" and
    # "this gate never worked out what the engine pins" are different facts and
    # a reader of the exit status has to be able to tell them apart.
    try:
        locks = read_locks(Path(args.engine_root))
    except EnginePinError as exc:
        print(exc, file=sys.stderr)
        return 2
    seen = lock_versions(locks, relevant)
    coverage = [
        f"  engine locks read: {len(locks)} — " + ", ".join(sorted(locks)),
    ]

    # NOT a try/except-pass. A `--mirror-at-base` that was handed a path this
    # tool cannot read is a broken invocation, and swallowing it would silently
    # demote every verdict to UNKNOWN. EXIT 2, not 1, and not a traceback.
    # An EMPTY file is fine: it is what the workflow writes for a mirror this PR
    # created, and it derives "the mirror moved".
    base = None
    if args.mirror_at_base:
        base_path = Path(args.mirror_at_base)
        if not base_path.is_file():
            print(
                f"--mirror-at-base {base_path} is not a readable file, so the "
                "which-side-moved derivation cannot run. Refusing rather than "
                "falling back to an undiagnosed report: a checker that quietly "
                "stops using the evidence it was handed is the same defect one "
                "level up.",
                file=sys.stderr,
            )
            return 2
        base = _exact_pins(base_path)

    problems: list[str] = []
    directions: set[str] = set()
    # THE LOCKS DISAGREE AMONG THEMSELVES: there is no single pin to hold the
    # mirror to, so this fails and names every version and where it is locked.
    # Scoped to the relevant packages, as everything here is: a disagreement on
    # a package no mirror mirrors cannot move any verdict.
    disagreeing = {pkg for pkg, vers in seen.items() if len(vers) > 1}
    for pkg in sorted(disagreeing):
        shown = "; ".join(
            f"=={v} in {', '.join(files)}" for v, files in sorted(seen[pkg].items())
        )
        problems.append(
            f"{pkg}: the engine's locks disagree on its public version ({shown}) "
            "— there is no single pin to compare a mirror against"
        )
    # Fail closed on an emptied, comment-only, or partial mirror: the loop below
    # only walks pins that ARE present, so a mirror that drops a load-bearing pin
    # (or has none at all) would otherwise pass vacuously and stop turning the
    # schedule red on an engine bump — the only alarm while dumps are unhosted.
    for pkg in sorted(required):
        if pkg not in mirror:
            problems.append(
                f"{pkg}: REQUIRED exact pin is missing from the mirror — an "
                "emptied/comment-only/partial mirror must not pass the drift check"
            )
    for pkg, ver in sorted(mirror.items()):
        if pkg in disagreeing:
            continue  # already named above; no single pin to compare with
        engine_versions = seen.get(pkg)
        if not engine_versions:
            problems.append(
                f"{pkg}=={ver}: pinned in the mirror but NOT found in any of the "
                "engine's locks — remove it or add it to the engine"
            )
            continue
        (eng_ver,) = engine_versions
        if eng_ver != _public(ver):
            # STATE THE DISAGREEMENT, ATTRIBUTE NOTHING (internal ref): "the
            # engine moved; regenerate the mirror" in BOTH directions would
            # tell a PR that raises the mirror to undo its own change.
            direction = _direction(pkg, ver, base)
            directions.add(direction)
            note = ""
            if direction == _MIRROR_MOVED:
                was = base.get(pkg) if base else None
                note = (
                    f" [this PR moved the mirror: =={was} at the merge base]"
                    if was is not None
                    else " [this PR added this pin; it is absent at the merge base]"
                )
            elif direction == _ENGINE_MOVED:
                note = " [mirror unchanged at the merge base, so the engine moved]"
            problems.append(
                f"{pkg}: mirror pins =={ver}, the engine's locks pin =={eng_ver} "
                f"— these must match{note}"
            )

    if problems:
        # Name the mirror we were HANDED, never a hard-coded path: with two
        # mirrors checked in the same job, a fixed string would attribute every
        # drift to the tools/ copy and send the fix at the wrong file.
        print(
            f"ENGINE PIN DRIFT — {args.mirror} disagrees with the engine:",
            file=sys.stderr,
        )
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        # One remedy when the evidence settles the direction, both when it does
        # not. `directions` is empty when every problem is a missing pin or a
        # lock disagreement rather than a version disagreement with a mirror:
        # nothing moved in that case, so the paragraph would answer a question
        # nobody asked.
        if directions:
            verdict = directions.pop() if len(directions) == 1 else _UNKNOWN
            print(f"\n{_REMEDIES[verdict]}", file=sys.stderr)
        print(
            "\nEither way this is the stack-skew failure mode while it stands: "
            "prep/verify would run against a different stack than the edge. The "
            "detection is correct — do not loosen it; reconcile the two sides.",
            file=sys.stderr,
        )
        return 1

    print(
        f"engine pin OK: {args.mirror} — {len(mirror)} mirrored pin(s) match the "
        f"engine's locks, read from {len(locks)} lock file(s)"
    )
    for line in coverage:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

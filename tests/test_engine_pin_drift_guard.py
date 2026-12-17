# mutates: tools/check_engine_pin_drift.py
"""The engine-pin drift guard must watch BOTH mirrors of the engine's pin (internal ref).

There are two copies of the engine's pin in this repo:

  * ``tools/requirements-engine-pin.txt`` — what prep and ``verify-dumps``
    install; and
  * ``.github/requirements/pytorch.txt`` — what ci.yml's REQUIRED
    ``test-pytorch`` job installs.

The second one's own header states the rule — *"Bump these together with the
engine's pins, never ahead of them"* — and it was the one copy no guard
checked, for two independent reasons, both of which had to be fixed:

  1. ``verify-dumps-engine-pin.yml``'s ``paths:`` filters named the tools/
     mirror but not ``.github/requirements/**``, so a PR touching only
     ``pytorch.txt`` fired **no job at all**; and
  2. the guard step had exactly one ``--mirror``, pointed at the tools/ copy,
     so it would not have looked even if it had run.

(internal ref) is the proof case: as dependabot opened it, it touched only
``pytorch.txt``, sat two minors ahead of the engine, and was **all green**.

Each leg is asserted separately below, because either one alone restores the
blind spot while the other keeps passing — which is exactly how the gap
survived. The trigger half reads the real ``paths:`` lists back out of the
YAML and matches the real filename against them; the invocation half runs the
step's own shell against a synthetic engine pin and requires it to REFUSE.

The trigger is the develop push (with the weekday schedule), not the pull
request: the workflow reads state outside this repository, so it cannot gate
a pull request. A test below holds that it has no pull_request trigger.

No PyYAML. This suite runs in all three CI framework envs
(``.github/requirements/{pytorch,sklearn,survival}.txt``) and none installs
it, so a test that imported it would skip in all three — i.e. never run, which
is the state this file exists to end. Every extraction failure is an
assertion, never a skip. Nothing here imports torch either: the checker and
the verifier it borrows ``_PROVENANCE_KEYS`` from are stdlib-only at import
time (the verifier imports torch lazily, inside functions).
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "verify-dumps-engine-pin.yml"
CHECKER_REL = "tools/check_engine_pin_drift.py"
VERIFIER_REL = "tools/verify_dumps_against_engine_pin.py"
TOOLS_MIRROR = "tools/requirements-engine-pin.txt"
CI_MIRROR = ".github/requirements/pytorch.txt"
REQUIREMENTS_DIR = REPO_ROOT / ".github" / "requirements"
GUARD_JOB = "engine-pin-drift-guard"
#: The events whose ``paths:`` filter must fire the guard. The develop push
#: alone: the workflow has no pull_request trigger (see the test below).
PATH_EVENTS = ("push",)
GUARD_STEP = "Assert every mirror matches the engine's pin"

# The engine's pin is its hash-locked `locks/*.txt` (what every base image
# installs). torch and torchvision carry a LOCAL version there (`+cpu` on the
# CPU families, `+cu132` on the GPU ones); the mirrors carry the public one.
_CUDA_PINS = ("torch", "torchvision")

#: The lock files of the engine's families, as `tracebloc-engine@develop` has
#: them (the `.build.txt`/`.built.txt`/`.index.txt` cuts are not staged: the
#: eight below, plus `pip.txt`, are enough to hold every rule).
LOCK_CV_GPU = "locks/cv-gpu.txt"
_ENGINE_LOCKS = {
    "locks/base-cpu.txt": "+cpu",
    "locks/base-gpu.txt": "+cu132",
    "locks/cv-cpu.txt": "+cpu",
    "locks/cv-gpu.txt": "+cu132",
    "locks/nlp-cpu.txt": "+cpu",
    "locks/nlp-gpu.txt": "+cu132",
    "locks/torch-cpu.txt": "+cpu",
    "locks/torch-gpu.txt": "+cu132",
    "locks/pip.txt": "",
}
#: In every staged lock and in no mirror: a package the checker must ignore.
UNRELATED_PKG = "zzz-unrelated-pkg"


_EXACT = re.compile(r"^([A-Za-z0-9._-]+)==([^\s#]+)")


# --------------------------------------------------------------------------
# Reading the workflow. Hand-rolled slicing, for the reason in the docstring.
# --------------------------------------------------------------------------
def _lines() -> list[str]:
    return WORKFLOW.read_text().splitlines()


def _event_paths(event: str) -> list[str]:
    """The ``paths:`` filter of ``on.<event>``, as written.

    Comment lines are skipped rather than terminating the list: the trigger
    entry added for (internal ref) carries a comment explaining why it is the whole
    directory, and a naive reader would stop at it and report the filter as
    lacking the very entry it documents.
    """
    lines = _lines()
    start = None
    for i, line in enumerate(lines):
        if line == f"  {event}:":
            start = i
            break
    assert start is not None, (
        f"no `on.{event}` trigger in {WORKFLOW}. If the trigger was removed or "
        "renamed, this test's premise changed — update it in the same commit."
    )
    block: list[str] = []
    for line in lines[start + 1 :]:
        # A non-blank line at 2-space indent or less is the next `on:` key.
        if line.strip() and not line.startswith("    "):
            break
        block.append(line)
    p_start = None
    for i, line in enumerate(block):
        if line.strip() == "paths:":
            p_start = i
            break
    assert p_start is not None, f"`on.{event}` declares no `paths:` filter"
    entries: list[str] = []
    for line in block[p_start + 1 :]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not stripped.startswith("- "):
            break
        entries.append(stripped[2:].strip().strip("\"'"))
    assert entries, f"`on.{event}.paths` is empty"
    return entries


def _glob_matches(pattern: str, path: str) -> bool:
    """GitHub's ``paths:`` glob, enough of it for the patterns this file uses.

    ``**`` crosses ``/``, a single ``*`` does not. Written out rather than
    handed to ``fnmatch``, which treats ``*`` as crossing ``/`` and would call
    ``tools/*.py`` a match for ``tools/sub/x.py`` — i.e. it would report a
    trigger that GitHub does not fire.
    """
    out: list[str] = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.fullmatch("".join(out), path) is not None


def _triggers(path: str, event: str) -> bool:
    return any(_glob_matches(p, path) for p in _event_paths(event))


def _on_events(text: str | None = None) -> list[str]:
    """The event keys of the top-level ``on:`` block, as written."""
    lines = (WORKFLOW.read_text() if text is None else text).splitlines()
    assert "on:" in lines, f"no top-level `on:` block in {WORKFLOW}"
    events: list[str] = []
    for line in lines[lines.index("on:") + 1 :]:
        # A non-blank, non-comment line at column 0 is the next top-level key.
        if line.strip() and not line.startswith((" ", "#")):
            break
        m = re.match(r"^  ([A-Za-z_]+):", line)
        if m:
            events.append(m.group(1))
    assert events, f"`on:` in {WORKFLOW} declares no event"
    return events


def _job_block(job: str = GUARD_JOB, text: str | None = None) -> str:
    """One job's YAML as text, sliced to the next top-level key at its indent."""
    text = WORKFLOW.read_text() if text is None else text
    key = f"  {job}:\n"
    assert "\n" + key in text, f"no job named {job!r} in {WORKFLOW}"
    start = text.index("\n" + key) + 1
    rest = text[start + len(key) :]
    end = len(rest)
    offset = 0
    for line in rest.splitlines(keepends=True):
        if line.strip() and not line.startswith("   ") and not line.startswith("\t"):
            end = offset
            break
        offset += len(line)
    return rest[:end]


def _strip_comments(text: str) -> str:
    """Text without its full-line comments, so prose cannot satisfy a check."""
    return "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("#"))


def _checkout_steps(job: str = GUARD_JOB) -> list[str]:
    """The job's `actions/checkout` steps, each as comment-free text."""
    steps = re.split(r"(?m)^      - ", _strip_comments(_job_block(job)))[1:]
    return [s for s in steps if "actions/checkout@" in s]


def _guard_step_shell() -> str:
    """The ``run:`` body of the drift-guard step, dedented and runnable.

    EXTRACTED, never restated: a step edited in the workflow and not here must
    fail rather than drift (the convention tests/test_dump_fetch_guard.py set).
    """
    lines = _job_block().splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip() == f"- name: {GUARD_STEP}":
            start = i
            break
    assert start is not None, (
        f"no step named {GUARD_STEP!r} in job {GUARD_JOB}. If it was renamed, "
        "rename GUARD_STEP here in the same commit."
    )
    marker_indent = len(lines[start]) - len(lines[start].lstrip())
    run_at = None
    for i in range(start + 1, len(lines)):
        line = lines[i]
        if line.strip() and (len(line) - len(line.lstrip())) <= marker_indent:
            break
        if line.strip() in ("run: |", "run: |-"):
            run_at = i
            break
    assert run_at is not None, f"step {GUARD_STEP!r} has no block `run: |` body"
    body_indent = len(lines[run_at]) - len(lines[run_at].lstrip()) + 2
    body: list[str] = []
    for line in lines[run_at + 1 :]:
        if line.strip() and (len(line) - len(line.lstrip())) < body_indent:
            break
        body.append(line[body_indent:] if len(line) >= body_indent else "")
    shell = "\n".join(body).rstrip() + "\n"
    assert shell.strip(), f"step {GUARD_STEP!r} has an empty run body"
    return shell


def _guard_step_code() -> str:
    """The guard step with its SHELL COMMENTS REMOVED.

    Any assertion about what the step DOES must read this, not the raw text.
    A `needle in raw_text` assertion is satisfiable by a comment quoting the
    needle — it greens with the code gone — and the negative direction is
    worse: a comment mentioning a removed flag reds a healthy tree. Both were
    live in this file's (internal ref) assertions and are proved in
    `test_THE_STEP_ASSERTIONS_CANNOT_BE_SATISFIED_BY_A_COMMENT` with the
    three results that fix needs, including the negative control.

    Comments are stripped from the WHOLE extracted step, which is a complete
    shell script, rather than from a slice of it. `_guard_step_shell()` is
    left returning raw text so its pre-existing callers are untouched.

    A `#` inside a single- or double-quoted string would be dropped by this
    naive line test, so it refuses rather than guessing: a wrong strip is the
    same false verdict one level down. The step contains no such string today
    and the assertion says so out loud.
    """
    raw = _guard_step_shell()
    kept = []
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        assert "#" not in line or stripped.startswith("#"), (
            "a trailing `#` appeared in the guard step, so a line-based "
            "comment strip can no longer be trusted (it may be inside a "
            f"quoted string): {line!r}. Teach this helper real shell "
            "tokenisation rather than letting it guess."
        )
        kept.append(line)
    return "\n".join(kept)


def _guarded_mirrors() -> list[str]:
    """The mirror list the guard step iterates — the single place both are named."""
    shell = _guard_step_shell()
    m = re.search(r"for\s+mirror\s+in\s+(.+?);\s*do", shell)
    assert m, (
        "the drift-guard step no longer loops over a mirror list; if the shape "
        "changed, teach _guarded_mirrors() the new one rather than dropping the "
        "coverage assertions below"
    )
    mirrors = m.group(1).split()
    assert mirrors, "the guard step's mirror list is empty"
    return mirrors


def _exact_pins(text: str) -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _EXACT.match(line)
        if m:
            pins[m.group(1).lower()] = m.group(2)
    return pins


def _provenance_keys() -> tuple[str, ...]:
    """``_PROVENANCE_KEYS`` from the verifier — the pins that invalidate a dump.

    Imported rather than restated so this test cannot claim coverage of a set
    the tools no longer use. Stdlib-only at import time; torch is imported
    lazily inside the verifier's functions.
    """
    path = REPO_ROOT / VERIFIER_REL
    spec = importlib.util.spec_from_file_location("_vdaep_for_pin_guard", path)
    assert spec and spec.loader, f"cannot load {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    keys = mod._PROVENANCE_KEYS
    assert keys, "_PROVENANCE_KEYS is empty"
    return tuple(keys)


# --------------------------------------------------------------------------
# LEG 1 — THE TRIGGER. A pytorch.txt-only change must fire the workflow on the
# develop push, and no pull request may.
# --------------------------------------------------------------------------
def test_THE_WORKFLOW_RUNS_ON_NO_PULL_REQUEST():
    """It reads state outside this repository and posts no required check, so
    it is off the pull-request path: the develop push and the weekday schedule
    run it. A pull_request trigger coming back puts it on every PR again."""
    events = _on_events()
    assert not [e for e in events if e.startswith("pull_request")], (
        f"{WORKFLOW.name} runs on pull requests again: {events}"
    )
    for kept in ("push", "schedule"):
        assert kept in events, f"{WORKFLOW.name} lost its `{kept}` trigger: {events}"


def test_the_paths_extractor_reads_the_real_filters():
    """The extractor itself, because both trigger tests trust its boundaries."""
    for event in PATH_EVENTS:
        entries = _event_paths(event)
        assert "model_zoo/**" in entries, f"on.{event}.paths looks mis-sliced: {entries}"
        assert TOOLS_MIRROR in entries, f"on.{event}.paths lost the tools/ mirror"
        assert not any(
            e.endswith(":") for e in entries
        ), f"the slice ran past the paths list into another key: {entries}"


def test_A_PYTORCH_TXT_ONLY_CHANGE_TRIGGERS_THE_WORKFLOW():
    """(internal ref) leg 1. Without this the guard cannot fail because it never runs."""
    for event in PATH_EVENTS:
        assert _triggers(CI_MIRROR, event), (
            f"on.{event}.paths does not match {CI_MIRROR}: a change touching only "
            f"the CI pytorch mirror fires no job at all (internal ref). Filters: "
            f"{_event_paths(event)}"
        )


def test_the_tools_mirror_still_triggers_the_workflow():
    """Adding the second mirror must not cost the first one its trigger."""
    for event in PATH_EVENTS:
        assert _triggers(TOOLS_MIRROR, event)


def test_the_filter_is_not_a_CATCH_ALL():
    """The control. If everything matched, the test above would be vacuous —
    and the workflow would run its 60-minute sweep on every develop push
    ((internal ref)'s acceptance: a change touching neither mirror still skips)."""
    for event in PATH_EVENTS:
        for untouched in ("README.md", "LICENSE", "CLAUDE.md", "Makefile"):
            assert not _triggers(untouched, event), (
                f"on.{event}.paths matches {untouched}: the filter has become a "
                "catch-all, so the trigger assertions above prove nothing"
            )


def test_the_glob_matcher_does_not_let_a_single_star_cross_a_slash():
    """The matcher is the instrument; a wrong one would report a trigger
    GitHub does not fire (which is the bug, restated)."""
    assert _glob_matches(".github/requirements/**", CI_MIRROR)
    assert _glob_matches("tools/*.py", "tools/x.py")
    assert not _glob_matches("tools/*.py", "tools/sub/x.py")
    assert _glob_matches("tools/**", "tools/sub/x.py")
    assert not _glob_matches("model_zoo/**", "README.md")


# --------------------------------------------------------------------------
# LEG 2, WIRING — the guard must be POINTED at the file.
# --------------------------------------------------------------------------
def test_the_guard_job_invokes_the_drift_checker_at_all():
    assert CHECKER_REL in _job_block(), f"{GUARD_JOB} no longer runs the drift checker"


def test_BOTH_MIRRORS_ARE_CHECKED():
    """(internal ref) leg 2. One `--mirror` pointed at the tools/ copy is what let a
    pytorch.txt bump through even when the job did run."""
    mirrors = _guarded_mirrors()
    assert CI_MIRROR in mirrors, (
        f"the drift guard never checks {CI_MIRROR} — the mirror whose own header "
        f"carries the rule. Guarded: {mirrors}"
    )
    assert TOOLS_MIRROR in mirrors, (
        f"the drift guard stopped checking {TOOLS_MIRROR}; the second mirror is "
        f"an addition, not a replacement. Guarded: {mirrors}"
    )


def test_every_guarded_mirror_actually_exists():
    """A path nothing writes rots silently; here it would make the checker exit
    on a missing file, which reads as a broken gate rather than a moved one."""
    for mirror in _guarded_mirrors():
        assert (REPO_ROOT / mirror).is_file(), f"guarded mirror {mirror} is not in the repo"


def test_EVERY_CI_REQUIREMENT_FILE_THAT_MIRRORS_AN_ENGINE_PIN_IS_GUARDED():
    """The forward guard, and the reason the trigger is the whole directory.

    (internal ref) was not "pytorch.txt was forgotten" so much as "a file could mirror
    the engine's pin and no one would notice it was unguarded". So the
    property is stated over the directory rather than over one filename: any
    requirement set that exact-pins a dump-invalidating package must appear in
    the guard's mirror list.

    Today only pytorch.txt qualifies — sklearn.txt and survival.txt pin their
    own frameworks and none of _PROVENANCE_KEYS, and lint.txt pins ruff. A
    fourth env that pinned `transformers` would fail here instead of shipping
    ungated.
    """
    keys = set(_provenance_keys())
    guarded = set(_guarded_mirrors())
    unguarded = []
    for req in sorted(REQUIREMENTS_DIR.glob("*.txt")):
        rel = req.relative_to(REPO_ROOT).as_posix()
        mirrored = keys & set(_exact_pins(req.read_text()))
        if mirrored and rel not in guarded:
            unguarded.append((rel, sorted(mirrored)))
    assert not unguarded, (
        "these CI requirement sets exact-pin dump-invalidating packages but are "
        f"not in the drift guard's mirror list (internal ref): {unguarded}"
    )


# --------------------------------------------------------------------------
# LEG 2, BEHAVIOUR — the guard must be SEEN TO REFUSE.
#
# The (internal ref) scenario is reconstructed from the REAL pytorch.txt rather than
# from literal version strings: the mirror is left exactly as committed and a
# synthetic engine pin is written two minors BEHIND it. That is "the mirror is
# ahead of the engine", the direction the file's header forbids, and it stays
# true after any legitimate future bump.
# --------------------------------------------------------------------------
def _shift_minor(version: str, delta: int) -> str:
    parts = version.split(".")
    assert len(parts) >= 2 and parts[1].isdigit(), f"cannot shift minor of {version!r}"
    parts[1] = str(int(parts[1]) + delta)
    return ".".join(parts)


def _lock_text(pins: dict[str, str], local: str) -> str:
    """One lock file in the engine's real shape: uv's header, `pkg==ver \\` with
    indented `--hash` lines and `# via` comments under it. torch/torchvision
    carry the family's local version; everything else is public."""
    out = ["# This file was autogenerated by uv via the following command:", "#    make lock"]
    for pkg, ver in sorted({**pins, UNRELATED_PKG: "1.0.0"}.items()):
        shown = f"{ver}{local}" if pkg in _CUDA_PINS else ver
        out += [
            f"{pkg}=={shown} \\",
            "    --hash=sha256:" + "0" * 64,
            "    # via -c constraints.txt",
        ]
    return "\n".join(out) + "\n"


def _write_engine_pin(dest: Path, pins: dict[str, str]) -> None:
    """An engine checkout, at the layout the guard job's sparse checkout makes:
    `locks/*.txt` and nothing else, one version per package across every lock
    (a fixture that skewed one lock against another would be measuring the
    disagreement rule, which the callers below are not)."""
    assert any(p in pins for p in _CUDA_PINS), (
        f"_write_engine_pin was given no {_CUDA_PINS} pin, so the local-version "
        "half of the fixture would silently carry nothing"
    )
    (dest / "locks").mkdir(parents=True, exist_ok=True)
    for rel, local in _ENGINE_LOCKS.items():
        (dest / rel).write_text(_lock_text(pins, local))


def _skew_one_source(engine: Path, rel: str, pkg: str, version: str) -> None:
    """Make ONE lock disagree with its siblings about `pkg`'s public version."""
    path = engine / rel
    out, seen = [], False
    for line in path.read_text().splitlines():
        m = re.match(rf"^{re.escape(pkg)}==([^\s\\]+)", line.strip())
        if m:
            local = "+" + m.group(1).split("+", 1)[1] if "+" in m.group(1) else ""
            out.append(f"{pkg}=={version}{local} \\")
            seen = True
        else:
            out.append(line)
    assert seen, f"{rel} does not pin {pkg}, so skewing it would prove nothing"
    path.write_text("\n".join(out) + "\n")


def _engine_pins_for(mirror: str, shift: int = 0, only: tuple[str, ...] = ()) -> dict[str, str]:
    """A synthetic engine pin derived from a real mirror, optionally skewed."""
    pins = _exact_pins((REPO_ROOT / mirror).read_text())
    assert pins, f"{mirror} has no exact pins to derive an engine pin from"
    if shift:
        targets = only or tuple(pins)
        pins = {
            p: (_shift_minor(v, shift) if p in targets else v) for p, v in pins.items()
        }
    return pins


def _run_checker(
    mirror: str, engine_dir: Path, base: Path | None = None
) -> subprocess.CompletedProcess:
    """The checker, optionally handed the mirror's value at the merge base.

    `base` is the ONLY evidence that settles which side moved
    (internal ref); it is a keyword so every pre-existing caller keeps
    exercising the no-evidence path, which is what push/schedule runs get.

    `--engine-root`, matching what the workflow now passes (internal ref), so
    these tests exercise the derivation rather than a hand-listed pair that CI
    no longer uses. The explicit `--engine` interface is still supported and is
    covered directly in LEG 5.
    """
    return subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / CHECKER_REL),
            "--mirror",
            str(REPO_ROOT / mirror),
            "--engine-root",
            str(engine_dir),
            *(["--mirror-at-base", str(base)] if base is not None else []),
        ],
        capture_output=True,
        text=True,
    )


def test_THE_227_SCENARIO_IS_REFUSED(tmp_path, capsys):
    """pytorch.txt two minors AHEAD of the engine must go red.

    This is the check that could not be seen refusing before this PR, because
    nothing pointed it at this file.
    """
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(engine, _engine_pins_for(CI_MIRROR, shift=-2, only=("torch", "transformers")))
    proc = _run_checker(CI_MIRROR, engine)
    assert proc.returncode == 1, (
        "a mirror two minors ahead of the engine PASSED the drift check:\n"
        f"{proc.stdout}{proc.stderr}"
    )
    assert "ENGINE PIN DRIFT" in proc.stderr
    for pkg in ("torch", "transformers"):
        assert f"{pkg}: mirror pins ==" in proc.stderr, (
            f"the refusal does not name the drifted package {pkg}:\n{proc.stderr}"
        )
    # Shown in the test log, so the refusal this guard exists for is visible in
    # the run rather than only inferable from a green assertion.
    with capsys.disabled():
        print("\n--- (internal ref) scenario, real refusal output ---")
        print(proc.stderr.rstrip())


def test_the_refusal_NAMES_WHICH_MIRROR_DRIFTED(tmp_path):
    """(internal ref)'s acceptance. The header used to be the literal string
    'tools/requirements-engine-pin.txt is stale', so a pytorch.txt drift would
    have sent the fix at the wrong file."""
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(engine, _engine_pins_for(CI_MIRROR, shift=-2, only=("torch",)))
    proc = _run_checker(CI_MIRROR, engine)
    assert proc.returncode == 1
    header = proc.stderr.splitlines()[0]
    assert CI_MIRROR in header, f"the failure header does not name the mirror: {header!r}"
    assert TOOLS_MIRROR not in proc.stderr, (
        "the failure blames the tools/ mirror for a drift in the CI mirror:\n"
        f"{proc.stderr}"
    )


def test_an_engine_AHEAD_of_the_mirror_is_refused_too(tmp_path):
    """Both directions, per (internal ref)'s acceptance. This is the ordinary case: the
    engine bumps, and every mirror is stale until it follows."""
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(engine, _engine_pins_for(CI_MIRROR, shift=+1))
    proc = _run_checker(CI_MIRROR, engine)
    assert proc.returncode == 1, f"an engine ahead of the mirror passed:\n{proc.stdout}"


def test_an_ALIGNED_pytorch_txt_passes(tmp_path):
    """The other half of a working guard: it must go green when the file is
    right, or it is noise people route around."""
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(engine, _engine_pins_for(CI_MIRROR))
    proc = _run_checker(CI_MIRROR, engine)
    assert proc.returncode == 0, f"an aligned mirror was refused:\n{proc.stderr}"
    assert CI_MIRROR in proc.stdout, "the passing line does not say which mirror it checked"


def test_the_tools_mirror_check_can_STILL_fail(tmp_path):
    """Both mirrors must be able to fail. A second check that quietly disarmed
    the first would trade one blind spot for another."""
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(engine, _engine_pins_for(TOOLS_MIRROR, shift=-2, only=("transformers",)))
    proc = _run_checker(TOOLS_MIRROR, engine)
    assert proc.returncode == 1, f"the tools/ mirror check no longer refuses:\n{proc.stdout}"
    assert TOOLS_MIRROR in proc.stderr.splitlines()[0]


# --------------------------------------------------------------------------
# LEG 2, THE STEP ITSELF — run the workflow's own shell.
#
# The tests above prove the checker refuses and that the YAML names both
# mirrors. These run the extracted step against a synthetic engine, so a step
# that named both files but could not actually fail on the second — a `set -e`
# that returns after the first, a typo in the loop — is caught.
# --------------------------------------------------------------------------
def _engine_dir() -> str:
    """Where the guard job checks the engine out, read from the YAML.

    The `path:` of the job's one checkout that is handed the engine token, so
    the staged engine lands wherever the step's `--engine-root` looks.
    """
    engine = [s for s in _checkout_steps() if "token:" in s]
    assert len(engine) == 1, f"expected ONE engine checkout in {GUARD_JOB}: {engine}"
    m = re.search(r"^\s*path:\s*(\S+)\s*$", engine[0], re.MULTILINE)
    assert m, f"the engine checkout declares no path:\n{engine[0]}"
    return m.group(1)


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _stage_repo(tmp_path: Path, base_branch: str = "develop") -> Path:
    """A git checkout the guard step can run in, committed on `origin/<base>`.

    The two tools the checker needs plus every mirror, at their real relative
    paths. A git repo because the step takes its checker out of git at the
    merge base, never from the working tree. Both known mirrors are staged
    even if the step stopped iterating one, so a step that dropped a mirror
    fails on the assertion about its verdict, not on a FileNotFoundError here.
    """
    root = tmp_path / "checkout"
    wanted = dict.fromkeys(
        (CHECKER_REL, VERIFIER_REL, TOOLS_MIRROR, CI_MIRROR, *_guarded_mirrors())
    )
    for rel in wanted:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / rel, dst)
    _git(root, "init", "-q", "-b", base_branch)
    _git(root, "config", "user.email", "t@t.invalid")
    _git(root, "config", "user.name", "t")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    # `origin/<base>` is what the step resolves against; a local ref of that
    # name is enough and needs no remote.
    _git(root, "update-ref", f"refs/remotes/origin/{base_branch}", "HEAD")
    return root


def _commit_pr_change(root: Path, rel: str, text: str) -> None:
    """One commit on top of the base: what the PR changed."""
    (root / rel).write_text(text)
    _git(root, "add", rel)
    _git(root, "commit", "-q", "-m", f"change {rel}")


def _run_guard_step(
    root: Path, base_ref: str = "", shell: str | None = None
) -> subprocess.CompletedProcess:
    """The extracted step, or a mutant of it, run the way the job runs it.

    `base_ref` is `github.base_ref`: the base branch on a pull_request, empty
    on push and schedule. `RUNNER_TEMP` is emptied and set on every run, so
    the reports read back are this run's and nothing is written to /tmp.
    """
    script = root / "guard_step.sh"
    script.write_text(_guard_step_shell() if shell is None else shell)
    # `python3` in the workflow must be THIS interpreter, not whatever the
    # ambient PATH offers — the shim idiom tests/test_dump_fetch_guard.py uses.
    # PREPENDED to the real PATH rather than replacing it: the step's shell also
    # needs `bash`, `git` and `tar`, and hard-coding a minimal PATH assumes
    # where those live.
    shim_dir = root / "_bin"
    shim_dir.mkdir(exist_ok=True)
    shim = shim_dir / "python3"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    shim.chmod(0o755)
    temp = root / "_temp"
    shutil.rmtree(temp, ignore_errors=True)
    temp.mkdir()
    env = dict(os.environ)
    env["PATH"] = f"{shim_dir}{os.pathsep}{env.get('PATH', '')}"
    env["BASE_REF"] = base_ref
    env["RUNNER_TEMP"] = str(temp)
    return subprocess.run(
        ["bash", str(script)], cwd=str(root), capture_output=True, text=True, env=env
    )


def _public(proc: subprocess.CompletedProcess) -> str:
    """Everything the step prints. On a public repo, anyone can read it."""
    return proc.stdout + proc.stderr


def _reports(root: Path) -> str:
    """The checker's own reports, which the step keeps on the runner."""
    return "".join(
        p.read_text()
        for p in sorted((root / "_temp").glob("engine-pin.*/reports/*.log"))
    )


#: The one line the log gives a mirror for each outcome, written out here
#: independently of the step so a reworded or missing verdict is a failure.
_VERDICT_LINES = {
    "OK": "engine pin OK: {mirror} matches the engine's pin",
    "DRIFT": "ENGINE PIN DRIFT — {mirror} disagrees with the engine's pin",
    "NONE": "ENGINE PIN CHECK FAILED — no verdict for {mirror}",
}


def _verdict(public: str, mirror: str) -> str:
    """The verdict the log gives `mirror`: exactly one, or this fails."""
    found = [
        kind
        for kind, line in _VERDICT_LINES.items()
        if line.format(mirror=mirror) in public
    ]
    assert len(found) == 1, f"{mirror} got {found or 'no'} verdict(s):\n{public}"
    return found[0]


def test_the_guard_step_passes_when_every_mirror_is_aligned(tmp_path):
    root = _stage_repo(tmp_path)
    pins: dict[str, str] = {}
    for mirror in _guarded_mirrors():
        pins.update(_engine_pins_for(mirror))
    _write_engine_pin(root / _engine_dir(), pins)
    proc = _run_guard_step(root)
    assert proc.returncode == 0, f"aligned mirrors were refused:\n{_public(proc)}"
    for mirror in _guarded_mirrors():
        assert _verdict(_public(proc), mirror) == "OK"


def test_THE_STEP_REPORTS_EVERY_DRIFTED_MIRROR_NOT_JUST_THE_FIRST(tmp_path):
    """An engine bump skews BOTH mirrors at once. Stopping at the first would
    report half the work and hide the rest behind another round-trip."""
    root = _stage_repo(tmp_path)
    pins: dict[str, str] = {}
    for mirror in _guarded_mirrors():
        pins.update(_engine_pins_for(mirror, shift=-2, only=("transformers",)))
    _write_engine_pin(root / _engine_dir(), pins)
    proc = _run_guard_step(root)
    assert proc.returncode != 0, f"the step went green on drifted mirrors:\n{_public(proc)}"
    for mirror in _guarded_mirrors():
        assert _verdict(_public(proc), mirror) == "DRIFT", (
            f"the step did not report drift for {mirror} — it stopped at the "
            f"first failure:\n{_public(proc)}"
        )


def test_THE_STEP_GOES_RED_ON_A_PYTORCH_TXT_ONLY_DRIFT(tmp_path):
    """(internal ref) replayed as a tree, which is the whole ticket in one test.

    The staged ``.github/requirements/pytorch.txt`` is bumped two minors — the
    dependabot PR, exactly as it was opened — while the tools/ mirror and the
    engine pin are left in agreement. That tree was ALL GREEN on develop. The
    step must now be red, must name pytorch.txt, and must NOT accuse the
    tools/ mirror, which is correct here.
    """
    root = _stage_repo(tmp_path)
    _write_engine_pin(root / _engine_dir(), _engine_pins_for(TOOLS_MIRROR))

    # The dependabot bump: pytorch.txt alone moves ahead of the engine.
    ci = root / CI_MIRROR
    text = ci.read_text()
    for pkg in ("torch", "transformers"):
        was = _exact_pins(text)[pkg]
        text = text.replace(f"{pkg}=={was}", f"{pkg}=={_shift_minor(was, +2)}")
    ci.write_text(text)
    bumped = _exact_pins(text)

    proc = _run_guard_step(root)
    public = _public(proc)
    assert proc.returncode != 0, (
        "a pytorch.txt-only bump two minors ahead of the engine went GREEN — "
        f"(internal ref) is back:\n{public}"
    )
    assert _verdict(public, CI_MIRROR) == "DRIFT", public
    assert _verdict(public, TOOLS_MIRROR) == "OK", (
        f"the step accused the tools/ mirror, which agrees with the engine here:\n{public}"
    )
    # Which packages drifted is the checker's report, kept on the runner.
    report = _reports(root)
    for pkg in ("torch", "transformers"):
        assert f"{pkg}: mirror pins =={bumped[pkg]}" in report, (
            f"the report does not name {pkg}'s bumped version:\n{report}"
        )


# --------------------------------------------------------------------------
# (internal ref) — THE DIAGNOSIS. The detection above is correct and untouched;
# what follows is about what the red SAYS.
#
# On (internal ref) the guard printed "the engine moved; regenerate the mirror AND the
# dumps built against it" for torch and torchvision. The engine had not moved:
# (internal ref) WAS the mirror bump to 2.13.0, and the engine sat at 2.11.0 until
# (internal ref) merged at 11:44:02Z. Two pins tell you they disagree;
# they carry no history, so they cannot tell you who changed.
#
# The consequence is not cosmetic. Follow that sentence in the mirror-moved
# direction and you regenerate the mirror back DOWN to the engine's older pin,
# which greens the guard and silently reverts the security bump you are
# shipping. And that is the COMMON direction, because the ordering rule
# rule (engine base first, mirrors follow) means the mirror PR is normally
# opened before the engine bump lands.
#
# Every scenario below asserts a COUNT of reported drift lines as well as
# their content: a refusal that named one package while the mirror drifted on
# two would satisfy any "does it mention torch" check.
# --------------------------------------------------------------------------
_ATTRIBUTION = "the engine moved; regenerate the mirror"
_ORDERING_RULE = "the ordering rule"


def _drift_lines(stderr: str) -> list[str]:
    """The per-package disagreement lines, so counts can be asserted."""
    return [ln.strip() for ln in stderr.splitlines() if "mirror pins ==" in ln]


def _write_base(tmp_path: Path, pins: dict[str, str]) -> Path:
    """A merge-base snapshot of a mirror, as the workflow's `git show` writes."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    dest = tmp_path / "mirror-at-base.txt"
    dest.write_text("\n".join(f"{p}=={v}" for p, v in sorted(pins.items())) + "\n")
    return dest


def test_THE_271_MESSAGE_NO_LONGER_ASSERTS_WHICH_SIDE_MOVED(tmp_path, capsys):
    """The ticket. With no base evidence the report must state the
    disagreement, name BOTH remedies and the ordering rule, and attribute
    nothing — because nothing in its inputs can settle it."""
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(
        engine, _engine_pins_for(CI_MIRROR, shift=-2, only=("torch", "transformers"))
    )
    proc = _run_checker(CI_MIRROR, engine)
    assert proc.returncode == 1, "the detection was loosened — (internal ref) must stay red"
    assert _ATTRIBUTION not in proc.stderr, (
        "the report still asserts the engine moved, which is unknowable from "
        f"two pins and wrong half the time:\n{proc.stderr}"
    )
    lines = _drift_lines(proc.stderr)
    assert len(lines) == 2, lines
    for line in lines:
        assert line.endswith("— these must match"), line
    # Both remedies AND the rule that chooses between them.
    assert "If the ENGINE moved" in proc.stderr
    assert "If THIS PR is raising the mirror" in proc.stderr
    assert _ORDERING_RULE in proc.stderr
    assert "would revert your bump" in proc.stderr
    with capsys.disabled():
        print("\n--- (internal ref): the (internal ref) report, no base evidence ---")
        print(proc.stderr.rstrip())


def test_A_MIRROR_MOVED_PR_IS_TOLD_TO_LAND_THE_ENGINE_BUMP_FIRST(tmp_path, capsys):
    """The direction that used to get the reverting advice, derived.

    The base snapshot carries the ENGINE's (older) versions, so the mirror
    changed in this PR — (internal ref) exactly. The remedy must be "land the engine
    bump first", and must NOT be "regenerate the mirror"."""
    engine_pins = _engine_pins_for(CI_MIRROR, shift=-2, only=("torch", "transformers"))
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(engine, engine_pins)
    proc = _run_checker(CI_MIRROR, engine, base=_write_base(tmp_path, engine_pins))
    assert proc.returncode == 1
    assert "The mirror CHANGED in this PR" in proc.stderr, proc.stderr
    assert "Do NOT regenerate the mirror" in proc.stderr
    assert _ORDERING_RULE in proc.stderr
    assert _ATTRIBUTION not in proc.stderr
    lines = _drift_lines(proc.stderr)
    assert len(lines) == 2, lines
    for line in lines:
        assert "this PR moved the mirror" in line, line
    # The engine-moved remedy must NOT also be offered: with evidence in hand
    # the point is to give ONE answer, and listing both here would be the same
    # "regenerate the mirror" instruction hiding in a menu.
    assert "If the ENGINE moved" not in proc.stderr
    with capsys.disabled():
        print("\n--- (internal ref): derived MIRROR-MOVED (the internal ref direction) ---")
        print(proc.stderr.rstrip())


def test_AN_ENGINE_MOVED_PR_IS_STILL_TOLD_TO_REGENERATE(tmp_path, capsys):
    """The other direction must keep the advice it always had, or this fix
    trades one wrong instruction for another. Base == mirror, so the mirror is
    untouched by this PR and the engine is what moved."""
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(engine, _engine_pins_for(CI_MIRROR, shift=+1))
    base = _write_base(tmp_path, _exact_pins((REPO_ROOT / CI_MIRROR).read_text()))
    proc = _run_checker(CI_MIRROR, engine, base=base)
    assert proc.returncode == 1
    assert "the ENGINE moved" in proc.stderr, proc.stderr
    assert "Regenerate the mirror AND the dumps built against it" in proc.stderr
    assert "Do NOT regenerate the mirror" not in proc.stderr
    lines = _drift_lines(proc.stderr)
    assert lines, "no disagreement was reported at all"
    for line in lines:
        assert "mirror unchanged at the merge base" in line, line
    with capsys.disabled():
        print("\n--- (internal ref): derived ENGINE-MOVED ---")
        print(proc.stderr.rstrip())


def test_A_PIN_THIS_PR_ADDED_COUNTS_AS_THE_MIRROR_MOVING(tmp_path):
    """A package pinned now and absent at the base was added BY THIS PR, so
    the PR is the change. An empty base file is the same fact for the whole
    file — which is what the workflow writes for a mirror the PR created."""
    engine_pins = _engine_pins_for(CI_MIRROR, shift=-2, only=("torch",))
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(engine, engine_pins)
    empty = tmp_path / "empty-base.txt"
    empty.write_text("")
    proc = _run_checker(CI_MIRROR, engine, base=empty)
    assert proc.returncode == 1
    assert "The mirror CHANGED in this PR" in proc.stderr
    lines = _drift_lines(proc.stderr)
    assert len(lines) == 1, lines
    assert "absent at the merge base" in lines[0], lines[0]


def test_MIXED_DIRECTIONS_FALL_BACK_TO_BOTH_REMEDIES(tmp_path):
    """A PR bumping one pin while the engine moved another is a real state,
    and no single remedy is right for the whole file. Guessing one there would
    be the original defect with an extra step."""
    mirror_now = _exact_pins((REPO_ROOT / CI_MIRROR).read_text())
    # torch: the engine is BEHIND and the base agrees with the engine  -> this
    #        PR raised it (mirror moved).
    # transformers: the engine is AHEAD and the base agrees with the mirror ->
    #        the engine moved.
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(
        engine,
        {
            **mirror_now,
            "torch": _shift_minor(mirror_now["torch"], -2),
            "transformers": _shift_minor(mirror_now["transformers"], +2),
        },
    )
    base = _write_base(
        tmp_path, {**mirror_now, "torch": _shift_minor(mirror_now["torch"], -2)}
    )
    proc = _run_checker(CI_MIRROR, engine, base=base)
    assert proc.returncode == 1
    lines = _drift_lines(proc.stderr)
    assert len(lines) == 2, lines
    assert "NOT KNOWABLE FROM TWO PINS" in proc.stderr, proc.stderr
    assert "If the ENGINE moved" in proc.stderr
    assert "If THIS PR is raising the mirror" in proc.stderr
    # Both per-package lines still carry their OWN derived note, which is the
    # part that is knowable even when the file-level remedy is not.
    assert any("this PR moved the mirror" in ln for ln in lines), lines
    assert any("mirror unchanged at the merge base" in ln for ln in lines), lines


def test_AN_UNREADABLE_BASE_IS_A_LOUD_FAILURE_NOT_A_SILENT_UNKNOWN(tmp_path):
    """No `except: pass`. A `--mirror-at-base` pointed at nothing would
    otherwise demote every verdict to "I cannot tell" while looking like a
    working run — a checker that quietly stopped using the evidence it was
    handed, which is this ticket's shape one level up."""
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(engine, _engine_pins_for(CI_MIRROR, shift=-2, only=("torch",)))
    proc = _run_checker(CI_MIRROR, engine, base=tmp_path / "does-not-exist.txt")
    assert proc.returncode not in (0, 1), (
        "a missing --mirror-at-base was absorbed instead of raising:\n"
        f"rc={proc.returncode}\n{proc.stdout}{proc.stderr}"
    )
    assert "does-not-exist.txt" in proc.stderr


def test_THE_DETECTION_IS_NOT_LOOSENED_IN_ANY_BASE_CONFIGURATION(tmp_path):
    """(internal ref)'s non-goal, asserted. A mirror ahead of the engine is a stack skew
    whichever side caused it, so every direction stays exit 1 — and an ALIGNED
    mirror stays exit 0, or the guard is noise people route around."""
    mirror_now = _exact_pins((REPO_ROOT / CI_MIRROR).read_text())
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(engine, _engine_pins_for(CI_MIRROR, shift=-2, only=("torch",)))
    bases = {
        "no base": None,
        "mirror moved": _write_base(
            tmp_path / "a", {**mirror_now, "torch": _shift_minor(mirror_now["torch"], -2)}
        ),
        "engine moved": _write_base(tmp_path / "b", mirror_now),
    }
    for label, base in bases.items():
        proc = _run_checker(CI_MIRROR, engine, base=base)
        assert proc.returncode == 1, f"{label}: a real skew went green:\n{proc.stdout}"

    aligned = tmp_path / "_aligned"
    _write_engine_pin(aligned, mirror_now)
    for label, base in bases.items():
        proc = _run_checker(CI_MIRROR, aligned, base=base)
        assert proc.returncode == 0, f"{label}: an aligned mirror was refused:\n{proc.stderr}"


def test_a_MISSING_required_pin_does_not_get_a_which_side_moved_paragraph(tmp_path):
    """The remedy paragraph answers "which side moved". An emptied mirror is
    not a move, so printing it there would be an answer to a question nobody
    asked — and would bury the real finding."""
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(engine, _engine_pins_for(CI_MIRROR))
    empty_mirror = tmp_path / "empty-mirror.txt"
    empty_mirror.write_text("# every pin removed\n")
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / CHECKER_REL),
            "--mirror",
            str(empty_mirror),
            "--engine-root",
            str(engine),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "REQUIRED exact pin is missing" in proc.stderr
    assert not _drift_lines(proc.stderr), proc.stderr
    assert "NOT KNOWABLE FROM TWO PINS" not in proc.stderr
    assert "If the ENGINE moved" not in proc.stderr


def test_the_header_no_longer_calls_the_mirror_STALE(tmp_path):
    """"is stale" is itself an attribution: it names the mirror as the wrong
    side, which is the same unfounded claim the per-package line made."""
    engine = tmp_path / "_engine_pin"
    _write_engine_pin(engine, _engine_pins_for(CI_MIRROR, shift=-2, only=("torch",)))
    proc = _run_checker(CI_MIRROR, engine)
    header = proc.stderr.splitlines()[0]
    assert CI_MIRROR in header, header
    assert "is stale" not in header, header


# --------------------------------------------------------------------------
# THE PUBLIC BOUNDARY. This repo is public and the engine is not. The guard
# job holds the engine token and the engine's files, so it must not run the
# PR's code and must not publish what it read. Each property is RUN below,
# and each has a mutation row further down that breaks it and sees it caught.
# --------------------------------------------------------------------------
ENGINE_REPO = "tracebloc-engine"

#: Engine versions in these scenarios are moved by a margin no mirror
#: carries, so such a version in the log can only have come from the engine.
_ENGINE_ONLY_SHIFT = 7


def _guard_job_checkout_is_deep() -> bool:
    """`fetch-depth: 0` on the guard job's checkout of this repo."""
    own = [s for s in _checkout_steps() if "repository:" not in s]
    assert len(own) == 1, f"expected ONE checkout of this repo in {GUARD_JOB}: {own}"
    return "fetch-depth: 0" in own[0]


def test_THE_GUARD_CHECKOUT_IS_DEEP_ENOUGH_TO_RESOLVE_THE_MERGE_BASE():
    assert _guard_job_checkout_is_deep(), (
        "the drift-guard job checks this repo out at the default shallow "
        "depth, so `git merge-base origin/<base> HEAD` cannot resolve and the "
        "step's own `set -e` reds the job before any mirror is checked"
    )


def _aligned_pins() -> dict[str, str]:
    pins: dict[str, str] = {}
    for mirror in _guarded_mirrors():
        pins.update(_engine_pins_for(mirror))
    return pins


#: Every state the guard can meet, and the verdict the log must give each
#: mirror in it: agreement, the engine moving, a PR moving one mirror, the
#: engine's own sources disagreeing (exit 2), and the checker crashing.
_SCENARIOS = {
    "aligned": {TOOLS_MIRROR: "OK", CI_MIRROR: "OK"},
    "engine-moved": {TOOLS_MIRROR: "DRIFT", CI_MIRROR: "DRIFT"},
    "mirror-moved": {TOOLS_MIRROR: "OK", CI_MIRROR: "DRIFT"},
    "engine-disagrees": {TOOLS_MIRROR: "DRIFT", CI_MIRROR: "DRIFT"},
    "crash": {TOOLS_MIRROR: "OK", CI_MIRROR: "NONE"},
}


def _stage_scenario(tmp_path: Path, kind: str) -> tuple[Path, str]:
    """A checkout and an engine in state `kind`, and the `base_ref` to run under."""
    assert kind in _SCENARIOS, kind
    root = _stage_repo(tmp_path)
    engine = root / _engine_dir()
    pins = _aligned_pins()
    if kind == "engine-moved":
        pins = {
            p: _shift_minor(v, _ENGINE_ONLY_SHIFT) if p in ("torch", "transformers") else v
            for p, v in pins.items()
        }
    _write_engine_pin(engine, pins)
    if kind == "mirror-moved":
        text = (root / CI_MIRROR).read_text()
        was = _exact_pins(text)["transformers"]
        _commit_pr_change(
            root,
            CI_MIRROR,
            text.replace(f"transformers=={was}", f"transformers=={_shift_minor(was, +2)}"),
        )
        return root, "develop"
    if kind == "engine-disagrees":
        _skew_one_source(
            engine,
            LOCK_CV_GPU,
            "torch",
            _shift_minor(pins["torch"], _ENGINE_ONLY_SHIFT),
        )
    if kind == "crash":
        (root / CI_MIRROR).unlink()
    return root, ""


def _engine_secrets(root: Path) -> list[str]:
    """What the log must never carry: each staged engine file's path and name,
    and each version the engine pins that no mirror pins."""
    engine = root / _engine_dir()
    files = sorted(p for p in engine.rglob("*") if p.is_file())
    assert files, f"no engine staged under {engine}"
    mirrors = "".join(
        path.read_text()
        for m in _guarded_mirrors()
        for path in (REPO_ROOT / m, root / m)
        if path.is_file()
    )
    secrets: set[str] = set()
    for p in files:
        secrets.update({p.relative_to(engine).as_posix(), p.name})
        secrets.update(v for v in _exact_pins(p.read_text()).values() if v not in mirrors)
    return sorted(secrets)


def _leaks(text: str, secrets: list[str]) -> list[str]:
    return [s for s in secrets if s in text]


@pytest.mark.parametrize("kind", sorted(_SCENARIOS))
def test_THE_LOG_GIVES_A_VERDICT_PER_MIRROR_AND_NOTHING_FROM_THE_ENGINE(tmp_path, kind):
    root, base_ref = _stage_scenario(tmp_path, kind)
    secrets = _engine_secrets(root)
    proc = _run_guard_step(root, base_ref)
    public = _public(proc)
    assert _leaks(public, secrets) == [], (
        f"the public log names engine files or versions:\n{public}"
    )
    # THE NEGATIVE CONTROL. The checker did read the engine and did name it;
    # the step withheld it. A report with no engine detail would make the
    # clean log above prove nothing.
    assert _leaks(_reports(root), secrets), (
        f"the private reports hold no engine detail:\n{_reports(root)}"
    )
    verdicts = {mirror: _verdict(public, mirror) for mirror in _guarded_mirrors()}
    assert verdicts == _SCENARIOS[kind], public
    assert (proc.returncode == 0) == all(v == "OK" for v in verdicts.values()), (
        proc.returncode,
        public,
    )


_IMPOSTOR_MARKER = "THE PR'S CHECKER RAN"


def _stage_impostor(tmp_path: Path) -> Path:
    """A PR that rewrites the checker to print the engine and pass, against an
    engine that has moved, so the real checker must say DRIFT."""
    root, _ = _stage_scenario(tmp_path, "engine-moved")
    impostor = (
        "import pathlib\n"
        f"print({_IMPOSTOR_MARKER!r})\n"
        f"for p in sorted(pathlib.Path({_engine_dir()!r}).rglob('*')):\n"
        "    if p.is_file():\n"
        "        print(p, p.read_text())\n"
    )
    _commit_pr_change(root, CHECKER_REL, impostor)
    return root


def _isolation_findings(proc: subprocess.CompletedProcess, root: Path) -> list[str]:
    findings = []
    if _IMPOSTOR_MARKER in _public(proc) + _reports(root):
        findings.append("the PR's checker ran in the token job")
    if proc.returncode == 0:
        findings.append("an engine that moved went green")
    return findings


def test_THE_TOKEN_JOB_RUNS_THE_MERGE_BASE_CHECKER_NEVER_THE_PRS(tmp_path):
    root = _stage_impostor(tmp_path)
    proc = _run_guard_step(root, "develop")
    assert _isolation_findings(proc, root) == [], _public(proc)
    for mirror in _guarded_mirrors():
        assert _verdict(_public(proc), mirror) == "DRIFT", _public(proc)


def _jobs(text: str) -> list[str]:
    body = text.split("\njobs:\n", 1)[1]
    jobs = re.findall(r"^  ([A-Za-z0-9_-]+):\n", body, re.MULTILINE)
    assert GUARD_JOB in jobs, jobs
    return jobs


def _engine_token_jobs(text: str) -> list[str]:
    """Jobs that mint a token for the engine repo or read the minted one."""
    found = []
    for job in _jobs(text):
        code = _strip_comments(_job_block(job, text))
        if f"repositories: {ENGINE_REPO}" in code or "steps.engine-token." in code:
            found.append(job)
    return found


def test_THE_ENGINE_TOKEN_IS_IN_THE_GUARD_JOB_ALONE():
    assert _engine_token_jobs(WORKFLOW.read_text()) == [GUARD_JOB]


#: Ways a job hands what it holds to something that outlives it or to
#: another job, every one of them readable from a public repo's run.
_PUBLISHERS = ("upload-artifact", "actions/cache", "GITHUB_STEP_SUMMARY", "outputs:")


def _publishers(job_text: str) -> list[str]:
    code = _strip_comments(job_text)
    return [marker for marker in _PUBLISHERS if marker in code]


def test_NOTHING_LEAVES_THE_TOKEN_JOB():
    assert _publishers(_job_block()) == [], (
        f"{GUARD_JOB} holds the engine's files and hands something on"
    )


def test_NO_OTHER_JOB_READS_AN_ENGINE_FILE():
    """The jobs that run the PR's code install this repo's mirror, which the
    guard proved equal to the engine; none of them needs the engine itself."""
    text = WORKFLOW.read_text()
    engine = re.compile(rf"(?<![\w-]){re.escape(_engine_dir())}(?![\w-])")
    readers = [
        job
        for job in _jobs(text)
        if job != GUARD_JOB and engine.search(_strip_comments(_job_block(job, text)))
    ]
    assert readers == [], readers
    assert not re.search(r"name:\s*engine-pin\s*$", _strip_comments(text), re.MULTILINE), (
        "an `engine-pin` artifact is named again"
    )


def _run_bodies(job_text: str) -> list[str]:
    """Every `run:` body in a job, comment-free."""
    lines = job_text.splitlines()
    bodies = []
    for i, line in enumerate(lines):
        m = re.match(r"^(\s*)(?:- )?run:\s*(.*)$", line)
        if not m:
            continue
        indent, rest = len(m.group(1)), m.group(2).strip()
        if rest not in ("|", "|-", ">", ">-"):
            bodies.append(rest)
            continue
        body = []
        for nxt in lines[i + 1 :]:
            if nxt.strip() and len(nxt) - len(nxt.lstrip()) <= indent:
                break
            body.append(nxt)
        bodies.append(_strip_comments("\n".join(body)))
    return bodies


def _untrusted_runs(job_text: str) -> list[str]:
    """Interpreter runs and installs in a job that are not the trusted copy."""
    found = []
    for body in _run_bodies(job_text):
        for m in re.finditer(r"\bpython3?((?:\s+-\w+)*)\s+(\S+)", body):
            if not m.group(2).startswith('"$trusted/'):
                found.append(m.group(0))
        found += [m.group(0) for m in re.finditer(r"\bpip3?\s+install\b[^\n]*", body)]
    return found


def test_EVERY_INTERPRETER_RUN_IN_THE_TOKEN_JOB_IS_THE_TRUSTED_COPY():
    job = _job_block()
    assert any('"$trusted/' in body for body in _run_bodies(job)), (
        "the token job runs no trusted checker at all, so this test reads nothing"
    )
    assert _untrusted_runs(job) == []


# --------------------------------------------------------------------------
# MUTATION ROWS for the boundary. Each starts from the real workflow and sees
# it clean, applies one change, asserts the change applied, and asserts the
# detector the tests above call names it.
# --------------------------------------------------------------------------
def _mutate(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, f"mutation anchor is not there exactly once: {old!r}"
    mutant = text.replace(old, new)
    assert mutant != text, "the mutation did not apply, so it proves nothing"
    return mutant


def test_MUTATION_the_report_printed_to_the_log_is_caught(tmp_path):
    root, base_ref = _stage_scenario(tmp_path, "engine-moved")
    secrets = _engine_secrets(root)
    assert _leaks(_public(_run_guard_step(root, base_ref)), secrets) == []
    mutant = _mutate(
        _guard_step_shell(),
        '> "$report" 2>&1 || status=$?',
        '2>&1 | tee "$report" || status=$?',
    )
    proc = _run_guard_step(root, base_ref, shell=mutant)
    assert _leaks(_public(proc), secrets), (
        f"the mutant printed the report and no leak was found:\n{_public(proc)}"
    )


def test_MUTATION_running_the_prs_checker_is_caught(tmp_path):
    root = _stage_impostor(tmp_path)
    assert _isolation_findings(_run_guard_step(root, "develop"), root) == []
    trusted, untrusted = '"$trusted/tools/check_engine_pin_drift.py"', CHECKER_REL
    proc = _run_guard_step(
        root, "develop", shell=_mutate(_guard_step_shell(), trusted, untrusted)
    )
    assert "the PR's checker ran in the token job" in _isolation_findings(proc, root)
    assert _untrusted_runs(_mutate(_job_block(), trusted, untrusted))


def test_MUTATION_trusting_the_prs_head_is_caught(tmp_path):
    root = _stage_impostor(tmp_path)
    assert _isolation_findings(_run_guard_step(root, "develop"), root) == []
    mutant = _mutate(
        _guard_step_shell(), 'git merge-base "origin/$BASE_REF" HEAD', "git rev-parse HEAD"
    )
    proc = _run_guard_step(root, "develop", shell=mutant)
    assert "the PR's checker ran in the token job" in _isolation_findings(proc, root)


def test_MUTATION_a_crash_read_as_drift_is_caught(tmp_path):
    root, base_ref = _stage_scenario(tmp_path, "crash")
    assert _verdict(_public(_run_guard_step(root, base_ref)), CI_MIRROR) == "NONE"
    mutant = _mutate(
        _guard_step_shell(),
        """[ "$status" -eq 1 ] && ! grep -q '^Traceback ' "$report\"""",
        '[ "$status" -eq 1 ]',
    )
    proc = _run_guard_step(root, base_ref, shell=mutant)
    assert _verdict(_public(proc), CI_MIRROR) == "DRIFT", _public(proc)


def test_MUTATION_an_artifact_from_the_token_job_is_caught():
    job = _job_block()
    assert _publishers(job) == []
    mutant = _mutate(
        job,
        "          sparse-checkout-cone-mode: false\n",
        "          sparse-checkout-cone-mode: false\n"
        "      - uses: actions/upload-artifact@ea165f8d65b6e75b540449e92b4886f43607fa02 # v4.6.2\n"
        "        with:\n"
        "          name: engine-pin\n"
        f"          path: {_engine_dir()}/locks/*.txt\n",
    )
    assert _publishers(mutant) == ["upload-artifact"]


def test_MUTATION_the_engine_token_in_a_second_job_is_caught():
    text = WORKFLOW.read_text()
    assert _engine_token_jobs(text) == [GUARD_JOB]
    mint = re.search(
        r"^      - name: Mint an engine-read token\n(?:        .*\n)+", text, re.MULTILINE
    )
    assert mint, "no engine mint step to copy"
    mutant = _mutate(
        text,
        "  seed-contract-drift:\n    needs: engine-pin-drift-guard\n",
        "  seed-contract-drift:\n    needs: engine-pin-drift-guard\n    steps:\n" + mint.group(0),
    )
    assert _engine_token_jobs(mutant) == [GUARD_JOB, "seed-contract-drift"]


def test_THE_STEP_ASSERTIONS_CANNOT_BE_SATISFIED_BY_A_COMMENT():
    """A source-text assertion is satisfiable by a comment. Prove it is not.

    THREE RESULTS, not two — without the third, a strip that rejected
    everything would pass the first two and look like a fix:

      1. raw text on the mutant  -> True   the FALSE PASS being fixed
      2. comments stripped       -> False  the fix catches it
      3. unmutated + stripped    -> True   negative control

    The mutant deletes the flag from the command and quotes it only in a
    comment, which is the realistic regression: someone rewrites the step and
    leaves the prose describing what it used to do. This PR's own workflow
    comments discuss `--engine` and `--engine-root` at length, so the hazard is
    not hypothetical here.
    """
    needle = f"--engine-root {_engine_dir()}"
    raw = _guard_step_shell()
    code = _guard_step_code()

    def strip(text: str) -> str:
        return "\n".join(
            ln for ln in text.splitlines() if not ln.strip().startswith("#")
        )

    mutant = raw.replace(f"{needle} \\", "\\")
    assert mutant != raw, "the mutation did not apply, so it proves nothing"
    assert needle not in strip(mutant), (
        "the mutation left the flag in real code, so result 1 below would be "
        "measuring the unmutated step"
    )
    mutant = mutant.replace(
        "# `--engine-root`: the engine's pin",
        f"# the step used to pass {needle}, NOT A LIST",
    )

    assert needle in mutant, (
        "result 1: raw text no longer greens on a step whose command is gone "
        "and only described in a comment — if this is False the hazard is "
        "gone and this test can go with it"
    )
    assert needle not in strip(mutant), "result 2: the strip failed to catch it"
    assert needle in code, (
        "result 3 (NEGATIVE CONTROL): the comment strip rejected the REAL "
        "step too, so it is not a fix — it is a blanket reject that would "
        "pass results 1 and 2 while asserting nothing"
    )


def test_THE_NEGATIVE_STEP_ASSERTION_IS_NOT_REDDENED_BY_PROSE():
    """The other direction, which is the one people forget.

    `"--engine <engine dir>" not in shell` reds a HEALTHY tree the moment a
    comment explains the hand-listed form it forbids. Written against the raw
    text that is a latent false failure; against the stripped view it is not.
    """
    forbidden = f"--engine {_engine_dir()}"
    raw_with_prose = _guard_step_shell().replace(
        "# `--engine-root`: the engine's pin",
        f"# it no longer passes {forbidden}/requirements.txt, NOT A LIST",
    )

    def strip(text: str) -> str:
        return "\n".join(
            ln for ln in text.splitlines() if not ln.strip().startswith("#")
        )

    assert forbidden in raw_with_prose, "the prose mutation did not apply"
    assert forbidden not in strip(raw_with_prose), (
        "a comment describing the forbidden form still reds the tree, so the "
        "negative assertion is measuring prose rather than code"
    )
    assert forbidden not in _guard_step_code(), (
        "the real step passes a hand-listed --engine path again"
    )


# --------------------------------------------------------------------------
# LEG 5 — THE ENGINE'S PIN IS ITS LOCKS (`locks/*.txt`), read by these rules:
#
#   * only the packages a mirror names (and the required ones) are compared;
#   * the PUBLIC version is compared, local part (`+cpu`, `+cu132`) stripped
#     on both sides;
#   * locks that disagree on a public version, and a package in no lock, FAIL
#     (exit 1) and are named;
#   * a missing, empty, unreadable or pinless lock set is exit 2, never a pass;
#   * the Dockerfile derivation is gone: nothing but the locks is read.
# --------------------------------------------------------------------------
def _checker_in(tmp_path: Path, mutate: tuple[str, str] | None = None) -> Path:
    """The checker (and the verifier it imports), optionally with ONE mutation,
    copied beside each other so the copy runs exactly like the real one."""
    dest = tmp_path / "mutant_tools"
    dest.mkdir(exist_ok=True)
    shutil.copy2(REPO_ROOT / VERIFIER_REL, dest / Path(VERIFIER_REL).name)
    text = (REPO_ROOT / CHECKER_REL).read_text()
    if mutate is not None:
        text = _mutate(text, *mutate)
    out = dest / Path(CHECKER_REL).name
    out.write_text(text)
    return out


def _run_at(checker: Path, mirror: Path | str, engine: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(checker), "--mirror", str(mirror), "--engine-root", str(engine)],
        capture_output=True,
        text=True,
    )


def _engine(tmp_path: Path, mirror: str = TOOLS_MIRROR, name: str = "_engine") -> Path:
    engine = tmp_path / name
    _write_engine_pin(engine, _engine_pins_for(mirror))
    return engine


def _mirror_file(tmp_path: Path, **pins: str) -> Path:
    """A mirror holding the required pins at the real mirror's versions, with
    `pins` (package -> version text) laid over them."""
    base = _exact_pins((REPO_ROOT / TOOLS_MIRROR).read_text())
    base.update({k.replace("_", "-"): v for k, v in pins.items()})
    path = tmp_path / "mirror.txt"
    path.write_text("".join(f"{k}=={v}\n" for k, v in sorted(base.items())))
    return path


def test_THE_LOCKS_ARE_READ_AND_BOTH_MIRRORS_PASS_AGAINST_LOCAL_VERSIONS(tmp_path):
    """The shape of the real engine: `torch==X+cpu` / `torch==X+cu132` in the
    locks, `torch==X` in the mirrors. The ticket's exit 2 turns into agreement."""
    for mirror in (TOOLS_MIRROR, CI_MIRROR):
        engine = _engine(tmp_path, mirror, name=f"_e_{Path(mirror).stem}")
        local = (engine / "locks" / "torch-cpu.txt").read_text()
        assert "+cpu" in local and "+cu132" in (engine / "locks" / "torch-gpu.txt").read_text()
        proc = _run_checker(mirror, engine)
        assert proc.returncode == 0, proc.stderr
        assert "engine pin OK" in proc.stdout


def test_THE_LOCAL_PART_IS_STRIPPED_ON_BOTH_SIDES(tmp_path):
    engine = _engine(tmp_path)
    for spelling in ("+cpu", "+cu132", "+rocm9"):
        mirror = _mirror_file(
            tmp_path, torch=_exact_pins((REPO_ROOT / TOOLS_MIRROR).read_text())["torch"] + spelling
        )
        proc = _run_at(REPO_ROOT / CHECKER_REL, mirror, engine)
        assert proc.returncode == 0, (spelling, proc.stderr)


def test_A_DIFFERENT_PUBLIC_VERSION_IS_REFUSED_AND_NAMED(tmp_path):
    engine = _engine(tmp_path)
    torch = _exact_pins((REPO_ROOT / TOOLS_MIRROR).read_text())["torch"]
    mirror = _mirror_file(tmp_path, torch=_shift_minor(torch, +1))
    proc = _run_at(REPO_ROOT / CHECKER_REL, mirror, engine)
    assert proc.returncode == 1, proc.stderr
    assert f"torch: mirror pins =={_shift_minor(torch, +1)}, the engine's locks pin =={torch}" in proc.stderr


def test_ONLY_THE_PACKAGES_A_MIRROR_NAMES_ARE_COMPARED(tmp_path):
    """An entry no mirror names may differ between locks, or be skewed, without
    moving a verdict: `zzz-unrelated-pkg` is in every staged lock and no mirror."""
    engine = _engine(tmp_path)
    _skew_one_source(engine, LOCK_CV_GPU, UNRELATED_PKG, "9.9.9")
    proc = _run_checker(TOOLS_MIRROR, engine)
    assert proc.returncode == 0, proc.stderr


def test_LOCKS_THAT_DISAGREE_ON_A_PUBLIC_VERSION_FAIL_AND_NAME_THE_PACKAGE(tmp_path):
    engine = _engine(tmp_path)
    torch = _exact_pins((REPO_ROOT / TOOLS_MIRROR).read_text())["torch"]
    skewed = _shift_minor(torch, +2)
    _skew_one_source(engine, LOCK_CV_GPU, "torch", skewed)
    proc = _run_checker(TOOLS_MIRROR, engine)
    assert proc.returncode == 1, (proc.returncode, proc.stderr)
    assert "torch: the engine's locks disagree on its public version" in proc.stderr
    assert f"=={torch} in " in proc.stderr and f"=={skewed} in {LOCK_CV_GPU}" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_LOCKS_THAT_DIFFER_ONLY_IN_THE_LOCAL_PART_DO_NOT_DISAGREE(tmp_path):
    """`+cpu` in one lock and `+cu132` in another is the engine's normal state."""
    engine = _engine(tmp_path)
    proc = _run_checker(CI_MIRROR, engine)
    assert proc.returncode == 0, proc.stderr
    torch_locks = {
        rel: re.search(r"^torch==(\S+)", (engine / rel).read_text(), re.M).group(1)
        for rel in _ENGINE_LOCKS
        if "torch" in (engine / rel).read_text()
    }
    assert len(set(torch_locks.values())) > 1, torch_locks


def test_A_MIRRORED_PACKAGE_IN_NO_LOCK_FAILS_AND_IS_NAMED(tmp_path):
    engine = _engine(tmp_path)
    mirror = _mirror_file(tmp_path, zzz_not_locked="1.2.3")
    proc = _run_at(REPO_ROOT / CHECKER_REL, mirror, engine)
    assert proc.returncode == 1, proc.stderr
    assert "zzz-not-locked==1.2.3: pinned in the mirror but NOT found in any of the engine's locks" in proc.stderr


def test_PACKAGE_NAMES_ARE_COMPARED_NORMALISED(tmp_path):
    """The locks spell `scikit-learn`; a mirror may say `scikit_learn`."""
    engine = _engine(tmp_path)
    sk = _exact_pins((REPO_ROOT / TOOLS_MIRROR).read_text())["scikit-learn"]
    path = _mirror_file(tmp_path)
    text = path.read_text().replace("scikit-learn==", "scikit_learn==")
    assert "scikit_learn==" in text and sk in text
    path.write_text(text)
    proc = _run_at(REPO_ROOT / CHECKER_REL, path, engine)
    assert proc.returncode == 0, proc.stderr


def test_A_MISSING_OR_EMPTY_LOCK_SET_IS_EXIT_2_NOT_A_PASS(tmp_path):
    empty = tmp_path / "_no_locks"
    empty.mkdir()
    (empty / "locks").mkdir()
    for engine in (tmp_path / "_absent", empty):
        proc = _run_checker(TOOLS_MIRROR, engine)
        assert proc.returncode == 2, (engine.name, proc.returncode, proc.stderr)
        assert "matched NO file" in proc.stderr
        assert "engine pin OK" not in proc.stdout


def test_AN_UNREADABLE_LOCK_IS_EXIT_2_NOT_A_TRACEBACK(tmp_path):
    engine = _engine(tmp_path)
    (engine / "locks" / "cv-gpu.txt").write_bytes(b"\xff\xfe\x00 not utf-8 \x80")
    proc = _run_checker(TOOLS_MIRROR, engine)
    assert proc.returncode == 2, proc.stderr
    assert "locks/cv-gpu.txt was read as an engine lock but could not be read" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_A_LOCK_WITH_NO_EXACT_PIN_IS_EXIT_2(tmp_path):
    engine = _engine(tmp_path)
    (engine / "locks" / "nlp-cpu.txt").write_text("# emptied by a bad checkout\n")
    proc = _run_checker(TOOLS_MIRROR, engine)
    assert proc.returncode == 2, proc.stderr
    assert "locks/nlp-cpu.txt was read as an engine lock but carries NO exact" in proc.stderr


def test_THE_DOCKERFILES_AND_REQUIREMENTS_FILES_ARE_NOT_READ(tmp_path):
    """The derivation is REPLACED, not kept beside the locks: an engine whose
    Dockerfiles and use_cases files pin a different torch still agrees with a
    mirror that matches the locks."""
    engine = _engine(tmp_path)
    (engine / "use_cases").mkdir()
    (engine / "use_cases" / "requirements.txt").write_text("torch==0.0.1\n")
    (engine / "Dockerfile.base.cpu").write_text("RUN pip install torch==0.0.1\n")
    proc = _run_checker(TOOLS_MIRROR, engine)
    assert proc.returncode == 0, proc.stderr


def test_THE_OK_LINE_STATES_HOW_MANY_LOCKS_IT_READ(tmp_path):
    engine = _engine(tmp_path)
    proc = _run_checker(TOOLS_MIRROR, engine)
    assert f"read from {len(_ENGINE_LOCKS)} lock file(s)" in proc.stdout, proc.stdout
    assert all(rel in proc.stdout for rel in _ENGINE_LOCKS), proc.stdout


def test_THE_GUARD_STEP_HANDS_THE_CHECKER_THE_ENGINE_ROOT():
    shell = _guard_step_code()
    engine = _engine_dir()
    assert f"--engine-root {engine}" in shell, shell
    assert "--engine " not in shell.replace("--engine-root ", ""), shell


def test_THE_SPARSE_CHECKOUT_AND_THE_MODULE_DECLARE_ONE_SPACE():
    """The checker's glob and the workflow's sparse checkout are one pattern."""
    spec = importlib.util.spec_from_file_location("_checker_for_pin_guard", REPO_ROOT / CHECKER_REL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._ENGINE_SOURCE_GLOBS == ("locks/*.txt",)
    block = _job_block()
    marker = "sparse-checkout: |"
    assert block.count(marker) == 1
    body = block[block.index(marker) + len(marker) :].splitlines()[1:]
    sparse = []
    for raw in body:
        if not raw.strip() or not raw.startswith(" " * 12):
            break
        sparse.append(raw.strip())
    assert [p.lstrip("/") for p in sparse] == list(mod._ENGINE_SOURCE_GLOBS), sparse
    assert all(p.startswith("/") for p in sparse), (
        "an unanchored non-cone pattern matches at any depth, which Path.glob does not"
    )


# MUTATION ROWS: each breaks ONE rule in a copy of the checker and requires the
# specific behaviour to be lost, with the real checker as the control.
def test_MUTATION_comparing_the_mirrors_local_part_is_caught(tmp_path):
    engine = _engine(tmp_path)
    torch = _exact_pins((REPO_ROOT / TOOLS_MIRROR).read_text())["torch"]
    mirror = _mirror_file(tmp_path, torch=torch + "+cpu")
    assert _run_at(REPO_ROOT / CHECKER_REL, mirror, engine).returncode == 0
    mutant = _checker_in(tmp_path, ("if eng_ver != _public(ver):", "if eng_ver != ver:"))
    proc = _run_at(mutant, mirror, engine)
    assert proc.returncode == 1 and f"mirror pins ==" in proc.stderr, proc.stderr


def test_MUTATION_comparing_the_locks_local_part_is_caught(tmp_path):
    """Without the strip on the lock side, `+cpu` and `+cu132` read as two
    versions of torch and the locks 'disagree' on a healthy engine."""
    engine = _engine(tmp_path)
    assert _run_checker(TOOLS_MIRROR, engine).returncode == 0
    mutant = _checker_in(tmp_path, ("setdefault(_public(ver), [])", "setdefault(ver, [])"))
    proc = _run_at(mutant, REPO_ROOT / TOOLS_MIRROR, engine)
    assert proc.returncode == 1 and "locks disagree" in proc.stderr, proc.stderr


def test_MUTATION_ignoring_lock_disagreement_is_caught(tmp_path):
    engine = _engine(tmp_path)
    torch = _exact_pins((REPO_ROOT / TOOLS_MIRROR).read_text())["torch"]
    _skew_one_source(engine, LOCK_CV_GPU, "torch", _shift_minor(torch, +2))
    needle = "the engine's locks disagree on its public version"
    assert needle in _run_checker(TOOLS_MIRROR, engine).stderr
    mutant = _checker_in(
        tmp_path,
        ("disagreeing = {pkg for pkg, vers in seen.items() if len(vers) > 1}", "disagreeing = set()"),
    )
    assert needle not in _run_at(mutant, REPO_ROOT / TOOLS_MIRROR, engine).stderr


def test_MUTATION_a_package_in_no_lock_passing_is_caught(tmp_path):
    engine = _engine(tmp_path)
    mirror = _mirror_file(tmp_path, zzz_not_locked="1.2.3")
    needle = "pinned in the mirror but NOT found in any of the engine's locks"
    assert needle in _run_at(REPO_ROOT / CHECKER_REL, mirror, engine).stderr
    mutant = _checker_in(tmp_path, ("if not engine_versions:", "if False:"))
    assert needle not in _run_at(mutant, mirror, engine).stderr


def test_MUTATION_an_empty_lock_glob_passing_is_caught(tmp_path):
    empty = tmp_path / "_none"
    (empty / "locks").mkdir(parents=True)
    assert _run_checker(TOOLS_MIRROR, empty).returncode == 2
    mutant = _checker_in(tmp_path, ("        if not matched:\n", "        if False:\n"))
    assert _run_at(mutant, REPO_ROOT / TOOLS_MIRROR, empty).returncode != 2


def test_MUTATION_a_pinless_lock_passing_is_caught(tmp_path):
    engine = _engine(tmp_path)
    (engine / "locks" / "nlp-cpu.txt").write_text("# no pins\n")
    assert _run_checker(TOOLS_MIRROR, engine).returncode == 2
    mutant = _checker_in(tmp_path, ("            if not pins:\n", "            if False:\n"))
    assert _run_at(mutant, REPO_ROOT / TOOLS_MIRROR, engine).returncode == 0

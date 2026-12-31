"""Every branch in verify-dumps-engine-pin.yml can be reached by a trigger.

The workflow runs on a push to develop, on a schedule and by hand. A condition
that names another event, or that reads a value only another event sets, is a
branch no run takes, and it tells a reader the event is covered. A pull_request
trigger stays out for the reason the workflow's header gives.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import workflow_text as wf

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "verify-dumps-engine-pin.yml"

_PULL_REQUEST = {"pull_request", "pull_request_target"}
#: The events that set each value a workflow can read about its event. A value
#: missing here is reported, never assumed reachable.
_SET_BY = {
    "github.base_ref": _PULL_REQUEST,
    "github.head_ref": _PULL_REQUEST,
    "github_base_ref": _PULL_REQUEST,
    "github_head_ref": _PULL_REQUEST,
    "github.event.pull_request": _PULL_REQUEST,
    "github.event.number": _PULL_REQUEST,
    "github.event.inputs": {"workflow_dispatch"},
    "inputs": {"workflow_dispatch"},
    "github.event.schedule": {"schedule"},
}
_READS = re.compile(
    r"(?i)(?<![\w.-])(github\.event\.\w+|github\.(?:base|head)_ref|github_(?:base|head)_ref|inputs(?=\.\w))"
)
_NAMES_EVENT = re.compile(r"(?i)github[._]event_name")
#: `github.event_name == 'x'`, or the shell's `"${{ github.event_name }}" = "x"`.
_COMPARES_EVENT = re.compile(r"""(?i)github[._]event_name(?:\s*\}\})?["']?\s*[!=]?=\s*["']?(\w+)""")


def _text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def _split(text: str) -> tuple[list[str], str]:
    """The trigger names, and the rest of the workflow without its comments."""
    lines = wf.strip_comments(text).splitlines()
    assert lines.count("on:") == 1, "expected one block-form top-level `on:`"
    start = lines.index("on:") + 1
    end = next(i for i in range(start, len(lines)) if lines[i].strip() and not lines[i].startswith(" "))
    # Whatever sits at the event indent, so a quoted key is not overlooked.
    triggers = [ln.strip().split(":")[0].strip("'\"") for ln in lines[start:end] if re.match(r"  \S", ln)]
    assert triggers, "no trigger parsed under `on:`"
    return triggers, "\n".join(lines[: start - 1] + lines[end:])


def _findings(text: str) -> list[str]:
    triggers, code = _split(text)
    found = [f"runs on {t}" for t in triggers if t in _PULL_REQUEST]
    for value in sorted({v.lower() for v in _READS.findall(code)}):
        if not _SET_BY.get(value, set()) & set(triggers):
            found.append(f"reads {value}, which no trigger sets")
    compared = _COMPARES_EVENT.findall(code)
    found += [f"compares the event with {e}, which is no trigger" for e in sorted(set(compared) - set(triggers))]
    if len(compared) != len(_NAMES_EVENT.findall(code)):
        found.append("reads the event name other than to compare it with one event")
    return found


def test_every_branch_is_reachable_and_no_pull_request_runs_it():
    triggers, code = _split(_text())
    assert sorted(triggers) == ["push", "schedule", "workflow_dispatch"]
    assert _READS.findall(code), "the workflow reads no event value, so nothing was checked"
    assert _findings(_text()) == []


@pytest.mark.parametrize("key", ["pull_request", "pull_request_target", '"pull_request"'])
def test_a_pull_request_trigger_is_reported(key):
    mutant = wf.mutate(_text(), "\n  workflow_dispatch:\n", f"\n  {key}:\n  workflow_dispatch:\n")
    assert _findings(mutant) == [f"runs on {key.strip(chr(34))}"]


@pytest.mark.parametrize(
    "condition, finding",
    [
        ("github.event_name != 'pull_request'", "compares the event with pull_request, which is no trigger"),
        ('"${{ github.event_name }}" = "merge_group"', "compares the event with merge_group, which is no trigger"),
        ("contains('push', github.event_name)", "reads the event name other than to compare it with one event"),
        ("github.base_ref != ''", "reads github.base_ref, which no trigger sets"),
        ('[ -n "$GITHUB_HEAD_REF" ]', "reads github_head_ref, which no trigger sets"),
        ("github.event.pull_request.draft", "reads github.event.pull_request, which no trigger sets"),
        ("github.event.release.draft", "reads github.event.release, which no trigger sets"),
    ],
)
def test_a_branch_no_trigger_reaches_is_reported(condition, finding):
    step = f"      - run: true\n        if: {condition}\n"
    assert _findings(_text() + step) == [finding]


@pytest.mark.parametrize("condition", ["github.event_name == 'schedule'", "inputs.engine-ref != ''"])
def test_a_branch_a_trigger_reaches_is_not_reported(condition):
    assert _findings(_text() + f"      - run: true\n        if: {condition}\n") == []

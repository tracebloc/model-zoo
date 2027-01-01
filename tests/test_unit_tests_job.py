"""The one unit-suite check, `Unit tests`, posts from tests.yml and judges every suite there.

`Unit tests` is the check every train repo posts for its unit suite, from its one test
workflow, `.github/workflows/tests.yml`. Here it needs the framework suites beside it and
is green only when each succeeded. These tests read the real workflows and fail when:

* not exactly one job of tests.yml is named `Unit tests`, or a job of ci.yml is;
* tests.yml stops running on every pull request (a `pull_request:` trigger with no
  branch or path filter);
* the job does not need every suite of tests.yml (a job that needs no other job there;
  `coverage`, which reads the suites, is not one), or runs on anything but `always()`,
  where a failed suite would skip it and a skipped check reads as passing;
* its step, run as written, passes unless every suite succeeded.

The breaks at the bottom make one anchored edit to the real text and assert a finding.
No PyYAML: this suite runs in the framework environments (see workflow_text.py).
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
import workflow_text

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"
SUITE, CI = WORKFLOWS / "tests.yml", WORKFLOWS / "ci.yml"
CONTEXT = "Unit tests"
ALWAYS = "${{ always() }}"
STEP = "Every framework suite passed"


def _named(text: str) -> list[str]:
    return [j for j in workflow_text.jobs(text)
            if re.search(rf"(?m)^    name: {re.escape(CONTEXT)}\s*$", workflow_text.job_block(text, j))]


def _needs(block: str) -> list[str]:
    m = re.search(r"(?m)^    needs: \[([^\]]*)\]\s*$", block)
    return [n.strip() for n in m.group(1).split(",") if n.strip()] if m else []


def _pr_trigger(text: str) -> str | None:
    """The `pull_request:` block of the top-level `on:`, or None."""
    on = text.split("\non:\n", 1)[1].split("\n\n", 1)[0] if "\non:\n" in text else ""
    on = workflow_text.strip_comments(on)
    m = re.search(r"(?m)^  pull_request:\n((?:    .*\n?)*)", on + "\n")
    return m.group(1) if m else None


def findings(suite: str, ci: str) -> list[str]:
    out = []
    posting = _named(suite)
    if len(posting) != 1:
        return [f"{len(posting)} jobs of tests.yml are named {CONTEXT!r}, not one"]
    for jid in _named(ci):
        out.append(f"ci.yml's `{jid}` also posts {CONTEXT!r}")
    trigger = _pr_trigger(suite)
    if trigger is None:
        out.append("tests.yml does not run on `pull_request:`")
    elif re.search(r"(?m)^    (branches|branches-ignore|paths|paths-ignore):", trigger):
        out.append("tests.yml's `pull_request:` trigger is filtered, so some PR never posts it")
    jid = posting[0]
    block = workflow_text.job_block(suite, jid)
    every = workflow_text.jobs(suite)
    # A suite needs no other job of tests.yml; a job that does reads the suites.
    others = sorted(j for j in every if j != jid
                    and not set(_needs(workflow_text.job_block(suite, j))) & set(every))
    if sorted(_needs(block)) != others:
        out.append(f"`{jid}` needs {sorted(_needs(block))}, not every suite {others}")
    if not re.search(rf"(?m)^    if: {re.escape(ALWAYS)}\s*$", block):
        out.append(f"`{jid}` does not run on {ALWAYS}")
    if f"if: {ALWAYS}" not in workflow_text.strip_comments(block).split(f"- name: {STEP}", 1)[-1]:
        out.append(f"its step does not run on {ALWAYS}")
    return out


def _verdict(suite: str, results: list[str]) -> bool:
    block = workflow_text.job_block(suite, _named(suite)[0])
    shell = workflow_text.step_shell(block, STEP)
    done = subprocess.run(["bash", "-e", "-c", shell], env={"PATH": "/usr/bin:/bin", "RESULTS": " ".join(results)},
                          capture_output=True, timeout=30, check=False)
    return done.returncode == 0


def wrong_verdicts(suite: str) -> list[str]:
    """The suite results on which the step's verdict is not "every one succeeded"."""
    n = len(_needs(workflow_text.job_block(suite, _named(suite)[0]))) or 3
    cases = [["success"] * n, []]
    cases += [["success"] * (n - 1) + [r] for r in ("failure", "cancelled", "skipped")]
    return [" ".join(c) or "<none>" for c in cases
            if _verdict(suite, c) != (bool(c) and all(r == "success" for r in c))]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_unit_tests_posts_once_from_tests_yml_and_judges_every_suite():
    assert findings(_read(SUITE), _read(CI)) == []


def test_the_step_is_green_only_when_every_suite_succeeded():
    assert wrong_verdicts(_read(SUITE)) == []


BREAKS = [
    ("renamed", "suite", "    name: Unit tests\n", "    name: unit tests\n", "0 jobs of tests.yml"),
    ("a second poster in ci.yml", "ci", "  ruff:\n", "  ruff:\n    name: Unit tests\n", "also posts"),
    ("the PR trigger dropped", "suite", "  pull_request:\n    types: [opened, reopened, synchronize]\n", "",
     "does not run on `pull_request:`"),
    ("the PR trigger filtered", "suite", "    types: [opened, reopened, synchronize]\n",
     "    types: [opened, reopened, synchronize]\n    branches: [develop]\n", "is filtered"),
    ("a suite left out", "suite", "    needs: [test-pytorch, template-learns, test-sklearn, test-survival]\n    if: ${{ always() }}\n",
     "    needs: [test-pytorch, template-learns, test-sklearn]\n    if: ${{ always() }}\n", "not every suite"),
    ("a job that reads no suite is a suite", "suite",
     "  coverage:\n    needs: [test-pytorch, test-sklearn, test-survival]\n", "  coverage:\n", "not every suite"),
    ("the job not always", "suite", "    needs: [test-pytorch, template-learns, test-sklearn, test-survival]\n    if: ${{ always() }}\n",
     "    needs: [test-pytorch, template-learns, test-sklearn, test-survival]\n    if: ${{ !cancelled() }}\n", "does not run on"),
    ("the step not always", "suite", f"      - name: {STEP}\n        if: ${{{{ always() }}}}\n",
     f"      - name: {STEP}\n", "its step does not run"),
]


@pytest.mark.parametrize("label,which,old,new,finding", BREAKS, ids=[b[0] for b in BREAKS])
def test_each_break_is_caught(label, which, old, new, finding):
    suite, ci = _read(SUITE), _read(CI)
    if which == "suite":
        suite = workflow_text.mutate(suite, old, new)
    else:
        ci = workflow_text.mutate(ci, old, new)
    got = findings(suite, ci)
    assert any(finding in f for f in got), got


@pytest.mark.parametrize("old,new,wrong", [
    ('[ "$result" = success ]', '[ "$result" != x ]', "failure"),
    ('[ "$result" = success ]', '[ "$result" = success ] || [ "$result" = skipped ]', "skipped"),
    ('[ -n "${RESULTS// /}" ] || { echo "::error::no suite to judge"; exit 1; }', "true", "<none>"),
])
def test_a_step_that_passes_a_bad_result_is_caught(old, new, wrong):
    broken = workflow_text.mutate(_read(SUITE), old, new)
    assert any(wrong in v for v in wrong_verdicts(broken))

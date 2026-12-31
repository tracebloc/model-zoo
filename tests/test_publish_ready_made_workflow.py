"""publish-ready-made.yml keeps the rules its header and comments state.

The workflow starts on a push of templates to a publishing branch or by hand;
one publish per environment runs at a time and is never cancelled; its one job
runs under the publish condition and in the GitHub environment it publishes to;
and no checkout keeps its credential. Whole blocks are compared, so a key this
file does not name is a difference too. Each rule is broken below to see it
reported.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import workflow_text as wf

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "publish-ready-made.yml"

ENVIRONMENT = "${{ inputs.environment || (github.ref_name == 'main' && 'prod') || 'stg' }}"
CONDITION = "github.event_name == 'workflow_dispatch' || vars.PUBLISH_READY_MADE == 'true'"
TOP_LEVEL = ["name:", "on:", "permissions:", "concurrency:", "jobs:"]
JOBS = ["publish:"]
JOB_KEYS = ["name:", "if:", "runs-on:", "environment:", "timeout-minutes:", "steps:"]
#: ``main`` publishes to prod and any other ref to stg, so another branch, or a
#: tag, would publish to stg.
BLOCKS = {
    "on": """\
  push:
    branches: [staging, main]
    paths:
      - "model_zoo/**"
  workflow_dispatch:
    inputs:
      environment:
        description: "Where to publish"
        type: choice
        options: [stg, prod]
        required: true
      template:
        description: "One template id (empty: every template)"
        required: false
        default: ""
""",
    "permissions": "  contents: read\n",
    "concurrency": f"  group: publish-ready-made-{ENVIRONMENT}\n  cancel-in-progress: false\n",
}


def _text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def _code(text: str) -> list[str]:
    return [ln.rstrip() for ln in wf.strip_comments(text).splitlines() if ln.strip()]


def _block(text: str, key: str) -> str:
    """The lines under a top-level ``key:``, without comments or blank lines."""
    lines = _code(text)
    assert lines.count(f"{key}:") == 1, f"expected one block-form top-level `{key}:`"
    body = []
    for line in lines[lines.index(f"{key}:") + 1 :]:
        if not line.startswith(" "):
            break
        body.append(line + "\n")
    return "".join(body)


def _values(block: str, indent: int, key: str) -> list[str]:
    """Every value ``key`` has at ``indent`` spaces; a sound block gives one."""
    return re.findall(rf"(?m)^ {{{indent}}}{re.escape(key)}:[ \t]*(.*?)[ \t]*$", block)


def _findings(text: str) -> list[str]:
    # Keys as written, so one that is quoted or carries a comment is a difference.
    top = [ln.split(" ")[0] for ln in _code(text) if not ln.startswith(" ")]
    found = [] if top == TOP_LEVEL else [f"top-level keys are {top}"]
    found += [f"the `{key}:` block differs" for key, want in BLOCKS.items() if _block(text, key) != want]
    jobs = [ln.strip() for ln in _block(text, "jobs").splitlines() if re.match(r"  \S", ln)]
    if jobs != JOBS:
        return found + [f"jobs are {jobs}"]
    block = wf.strip_comments(wf.job_block(text, "publish")) + "\n"
    keys = [ln.split()[0] for ln in block.splitlines() if re.match(r" {4}\S", ln)]
    if keys != JOB_KEYS:
        found.append(f"publish: keys are {keys}")
    for key, want in (("if", CONDITION), ("environment", ENVIRONMENT)):
        if f"{key}:" in keys and _values(block, 4, key) != [want]:
            found.append(f"publish: {key} is {_values(block, 4, key)}")
    checkouts = [s for s in wf.steps(block) if "actions/checkout@" in s]
    assert checkouts, "no checkout found, so persist-credentials was not checked"
    for step in checkouts:
        if _values(step, 10, "persist-credentials") != ["false"]:
            found.append(f"publish: persist-credentials is {_values(step, 10, 'persist-credentials')}")
    return found


def test_the_publish_workflow_keeps_its_rules():
    assert _findings(_text()) == []


ON = "the `on:` block differs"
BRANCHES = "    branches: [staging, main]\n"
PATHS = '      - "model_zoo/**"\n'


@pytest.mark.parametrize(
    "old, new, finding",
    [
        ("\n  workflow_dispatch:\n", "\n  pull_request:\n  workflow_dispatch:\n", ON),
        ("\n  workflow_dispatch:\n", '\n  "pull_request":\n  workflow_dispatch:\n', ON),
        (BRANCHES, "    branches: [develop, staging, main]\n", ON),
        (BRANCHES, BRANCHES + "    tags: ['v*']\n", ON),
        (PATHS, PATHS + '      - "tools/**"\n', ON),
        ("contents: read", "contents: write", "the `permissions:` block differs"),
        ("cancel-in-progress: false", "cancel-in-progress: true", "the `concurrency:` block differs"),
        ("\njobs:\n", '\n"on": push\njobs:\n',
         "top-level keys are ['name:', 'on:', 'permissions:', 'concurrency:', '\"on\":', 'jobs:']"),
        (f"    if: {CONDITION}\n", "    if: true\n", "publish: if is ['true']"),
        (f"    environment: {ENVIRONMENT}\n", "",
         f"publish: keys are {[k for k in JOB_KEYS if k != 'environment:']}"),
        ("persist-credentials: false", "persist-credentials: true",
         "publish: persist-credentials is ['true']"),
    ],
    ids=["pull-request", "quoted-pull-request", "third-branch", "tags", "wider-paths", "permissions",
         "cancelled", "second-on", "condition-true", "no-environment", "kept-credential"],
)
def test_a_change_to_one_rule_is_reported(old, new, finding):
    assert _findings(wf.mutate(_text(), old, new)) == [finding]


def test_a_push_without_its_paths_filter_is_reported():
    code = "\n".join(_code(_text())) + "\n"
    assert _findings(code) == []
    assert _findings(wf.mutate(code, "    paths:\n" + PATHS, "")) == [ON]


@pytest.mark.parametrize(
    "line", ["permissions: write-all", "permissions:\n      contents: write", "continue-on-error: true", '"env": {}']
)
def test_a_key_added_to_the_job_is_reported(line):
    mutant = wf.mutate(_text(), "    steps:\n", f"    {line}\n    steps:\n")
    assert _findings(mutant) == [f"publish: keys are {[*JOB_KEYS[:-1], line.split()[0], 'steps:']}"]


@pytest.mark.parametrize("key", ["extra:", "extra: # note", '"extra":', "'extra' :", "? extra"])
def test_a_second_job_is_reported_however_its_name_is_written(key):
    job = f"\n  {key}\n    runs-on: ubuntu-latest\n    steps:\n      - run: true\n"
    assert _findings(_text() + job) == [f"jobs are {['publish:', key]}"]

"""publish-ready-made.yml keeps the rules its header and comments state.

The workflow starts on a push to a publishing branch or by hand; every job in
it runs under the publish condition and in the GitHub environment it publishes
to; and no checkout keeps its credential. Each rule is read from the workflow's
text, and each is broken below to see it reported.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import workflow_text as wf

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "publish-ready-made.yml"

TRIGGERS = ["push", "workflow_dispatch"]
#: ``main`` publishes to prod and any other ref to stg, so a third branch here
#: would publish to stg.
PUSH_BRANCHES = "[staging, main]"
CONDITION = "github.event_name == 'workflow_dispatch' || vars.PUBLISH_READY_MADE == 'true'"
ENVIRONMENT = "${{ inputs.environment || (github.ref_name == 'main' && 'prod') || 'stg' }}"


def _text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def _on_block(text: str) -> str:
    """The lines under the top-level ``on:``, comment-free."""
    lines = wf.strip_comments(text).splitlines()
    assert lines.count("on:") == 1, "expected one block-form top-level `on:`"
    body = []
    for line in lines[lines.index("on:") + 1 :]:
        if line.strip() and not line.startswith(" "):
            break
        body.append(line)
    return "\n".join(body) + "\n"


def _values(block: str, indent: int, key: str) -> list[str]:
    """Every value ``key`` has at ``indent`` spaces; a sound block gives one."""
    return re.findall(rf"(?m)^ {{{indent}}}{re.escape(key)}:[ \t]*(.*?)[ \t]*$", block)


def _findings(text: str) -> list[str]:
    found = []
    on = _on_block(text)
    # Whatever sits at the event indent, so a quoted key is not overlooked.
    triggers = [line.strip().rstrip(":") for line in re.findall(r"(?m)^  \S.*$", on)]
    if triggers != TRIGGERS:
        found.append(f"triggers are {triggers}")
    if _values(on, 4, "branches") != [PUSH_BRANCHES]:
        found.append(f"push branches are {_values(on, 4, 'branches')}")
    checkouts = 0
    for job in wf.jobs(text):
        block = wf.strip_comments(wf.job_block(text, job)) + "\n"
        if _values(block, 4, "if") != [CONDITION]:
            found.append(f"{job}: if is {_values(block, 4, 'if')}")
        if _values(block, 4, "environment") != [ENVIRONMENT]:
            found.append(f"{job}: environment is {_values(block, 4, 'environment')}")
        for step in wf.steps(block):
            if "actions/checkout@" not in step:
                continue
            checkouts += 1
            if _values(step, 10, "persist-credentials") != ["false"]:
                found.append(f"{job}: persist-credentials is {_values(step, 10, 'persist-credentials')}")
    assert checkouts, "no checkout found, so persist-credentials was not checked"
    return found


def test_the_publish_workflow_keeps_its_rules():
    assert _findings(_text()) == []


@pytest.mark.parametrize(
    "old, new, finding",
    [
        ("\n  workflow_dispatch:\n", "\n  pull_request:\n  workflow_dispatch:\n",
         "triggers are ['push', 'pull_request', 'workflow_dispatch']"),
        ("branches: [staging, main]", "branches: [develop, staging, main]",
         "push branches are ['[develop, staging, main]']"),
        (f"    if: {CONDITION}\n", "    if: true\n", "publish: if is ['true']"),
        (f"    environment: {ENVIRONMENT}\n", "", "publish: environment is []"),
        ("persist-credentials: false", "persist-credentials: true",
         "publish: persist-credentials is ['true']"),
    ],
    ids=["pull-request-trigger", "third-branch", "condition-true", "no-environment", "kept-credential"],
)
def test_a_change_to_one_rule_is_reported(old, new, finding):
    assert _findings(wf.mutate(_text(), old, new)) == [finding]

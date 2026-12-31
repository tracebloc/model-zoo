"""CI's `test-pytorch` shards run every test file exactly once, and nothing reads a part.

The split is `--shard` in tests/conftest.py; the shards and the `coverage` job that
combines them are in .github/workflows/tests.yml, ci-gate in .github/workflows/ci.yml.
`template-learns`, in tests.yml too, is split by template: tests/test_template_learns.py.
"""

import re

import conftest
import pytest
import workflow_text as wf
from test_mutation_selection import REPO_ROOT, _collect, _tree

TESTS = (REPO_ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
CI = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
JOB = wf.strip_comments(wf.job_block(TESTS, "test-pytorch"))


def _shards(job: str = JOB) -> list[int]:
    found = re.findall(r"^        shard: \[([0-9, ]+)\]$", job, re.MULTILINE)
    assert len(found) == 1, "the job has no single `shard: [1, 2, ...]` matrix"
    return [int(n) for n in found[0].split(",")]


def _needs(job: str, workflow: str = TESTS) -> set[str]:
    found = re.findall(r"^    needs: \[(.+)\]$", wf.job_block(workflow, job), re.MULTILINE)
    assert len(found) == 1, f"{job} has no single `needs: [...]` list"
    return set(found[0].split(", "))


@pytest.mark.parametrize("count", sorted({1, 2, len(_shards()), 7}))
def test_every_test_file_is_in_exactly_one_shard(count):
    on_disk = [p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "tests").rglob("*.py")]
    tests = [p for p in on_disk if re.search(r"/(test_[^/]*|[^/]*_test)\.py$", p)]
    assert len(tests) > 50, "found almost no test files, so this compares nothing"
    plan = conftest.shard_plan(REPO_ROOT, count)
    assert len(plan) == count and all(plan)
    assert sorted(f for files in plan for f in files) == sorted(tests)


def test_the_shards_together_select_what_an_unsharded_run_selects(tmp_path):
    root = _tree(tmp_path, files={
        "tests/test_new_template.py": "def test_new():\n    pass\n",
        "tests/deeper/nested_test.py": "def test_nested():\n    pass\n",
    })
    _, whole, _ = _collect(root, "tests/")
    assert {"test_new_template.py::test_new", "nested_test.py::test_nested"} <= whole
    count = len(_shards())
    parts = [_collect(root, "tests/", f"--shard={n}/{count}")[1] for n in _shards()]
    assert set().union(*parts) == whole
    assert sum(map(len, parts)) == len(whole), "a test runs in two shards"


def test_a_test_file_outside_the_plan_is_refused_not_left_out(tmp_path):
    root = _tree(tmp_path, files={"tests/check_odd.py": "def test_odd():\n    pass\n"})
    code, _, output = _collect(root, "-o", "python_files=*.py", "tests/", "--shard=1/3")
    assert code == pytest.ExitCode.USAGE_ERROR, output
    assert "tests/check_odd.py is in no shard" in output


@pytest.mark.parametrize("value", ["0/3", "4/3", "1/0", "3", "", "/3", "1/3/3", "a/b"])
def test_a_shard_that_does_not_exist_is_refused(tmp_path, value):
    code, _, output = _collect(_tree(tmp_path), "tests/", f"--shard={value}")
    assert code == pytest.ExitCode.USAGE_ERROR, output
    assert "is not I/N" in output


def test_the_balance_hints_name_real_test_files():
    planned = {f for files in conftest.shard_plan(REPO_ROOT, 1) for f in files}
    assert set(conftest.SHARD_SECONDS) <= planned


def test_ci_runs_every_shard_and_keeps_each_shards_coverage_apart():
    assert _shards() == list(range(1, len(_shards()) + 1))
    assert "      - run: pytest tests/ -v --shard=${{ matrix.shard }}/${{ strategy.job-total }}\n" in JOB
    assert "      COVERAGE_FILE: .coverage.test-pytorch-${{ matrix.shard }}\n" in JOB
    assert "          name: coverage-test-pytorch-${{ matrix.shard }}\n" in JOB
    assert "          path: .coverage.test-pytorch-${{ matrix.shard }}\n" in JOB
    assert not re.search(r"^    if:|continue-on-error|exclude:|include:", JOB, re.MULTILINE)


def test_ci_trains_every_part_of_the_templates():
    job = wf.strip_comments(wf.job_block(TESTS, "template-learns"))
    assert _shards(job) == list(range(1, len(_shards(job)) + 1))
    assert "      - run: pytest tests/test_template_learns.py -v -rPs --durations=15\n" in job
    assert "          MODEL_ZOO_LEARN: ${{ matrix.shard }}/${{ strategy.job-total }}" in job
    assert not re.search(r"^    if:|continue-on-error|exclude:|include:", job, re.MULTILINE)


def test_coverage_combines_every_job_that_records_it():
    recording = {
        job for job in wf.jobs(TESTS) if "COVERAGE_FILE:" in wf.strip_comments(wf.job_block(TESTS, job))
    }
    assert "test-pytorch" in recording
    assert _needs("coverage") == recording
    assert "          pattern: coverage-*\n" in wf.job_block(TESTS, "coverage")


def test_ci_gate_needs_every_other_job():
    assert _needs("ci-gate", CI) == set(wf.jobs(CI)) - {"ci-gate"}

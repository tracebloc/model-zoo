"""A model file that cites a test by name must cite one that exists.

A "see `test_x`" comment is a pointer a reader follows; a renamed or removed
test leaves it misleading. A test bound by assignment counts as defined.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
#: Directories the SDK's ``upload_model()`` leaves beside a template, holding a
#: verbatim copy of it. Gitignored (``tmpmodel_*/``), so absent from CI and
#: present in many checkouts: a stale copy must not fail a local run.
SCRATCH_DIR_PREFIX = "tmpmodel_"
CITE = re.compile(r"`(test_[A-Za-z0-9_]+)`")
DEF = re.compile(
    r"^\s*(?:(?:async\s+)?def (test_[A-Za-z0-9_]+)\(|(test_[A-Za-z0-9_]+)\s*=[^=])", re.M
)


def defined_in(text):
    return {n for pair in DEF.findall(text) for n in pair if n}


def _defined_tests():
    names = set()
    for path in (ROOT / "tests").rglob("*.py"):
        names |= defined_in(path.read_text(encoding="utf-8", errors="ignore"))
    return names


def dangling_citations(sources, defined, root=ROOT):
    """``{path: [names]}`` for each cited test name that is not defined."""
    found = {}
    for path in sources:
        missing = sorted(
            {n for n in CITE.findall(path.read_text(encoding="utf-8", errors="ignore"))
             if n not in defined}
        )
        if missing:
            found[str(path.relative_to(root))] = missing
    return found


def model_sources(root=ROOT):
    """Every committed model source: ``tmpmodel_*/`` scratch copies are skipped."""
    base = root / "model_zoo"
    return [
        p
        for p in base.rglob("*.py")
        if not any(part.startswith(SCRATCH_DIR_PREFIX) for part in p.relative_to(base).parts[:-1])
    ]


def test_model_sources_cite_only_tests_that_exist():
    sources = model_sources()
    assert sources, "no model sources found: the guard would pass vacuously"
    assert dangling_citations(sources, _defined_tests()) == {}


def test_the_guard_reports_a_citation_of_a_removed_test(tmp_path):
    src = tmp_path / "x.py"
    src.write_text("# see `test_was_removed_long_ago` and `test_still_here`\n")
    assert dangling_citations([src], {"test_still_here"}, root=tmp_path) == {
        "x.py": ["test_was_removed_long_ago"]
    }


def test_a_test_bound_by_assignment_counts_as_defined():
    text = "test_bound = make()\ndef test_plain():\n    pass\nx = test_not_bound == 1\n"
    assert defined_in(text) == {"test_bound", "test_plain"}


def test_sdk_scratch_copies_are_not_scanned(tmp_path):
    zoo = tmp_path / "model_zoo" / "tabular_regression" / "sklearn"
    (zoo / "tmpmodel_ridge").mkdir(parents=True)
    real = zoo / "ridge.py"
    real.write_text("# see `test_still_here`\n")
    (zoo / "tmpmodel_ridge" / "ridge.py").write_text("# see `test_renamed_since`\n")
    assert model_sources(tmp_path) == [real]

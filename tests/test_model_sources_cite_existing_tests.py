"""A model file that cites a test by name must cite one that exists.

A comment in a template that says "see `test_x`" is a pointer a reader follows.
When the test is renamed or folded into another, the pointer goes stale and the
comment misleads (model-zoo#693, a comment citing a removed test).
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CITE = re.compile(r"`(test_[A-Za-z0-9_]+)`")
DEF = re.compile(r"^\s*(?:async\s+)?def (test_[A-Za-z0-9_]+)\(", re.M)


def _defined_tests():
    names = set()
    for path in (ROOT / "tests").rglob("*.py"):
        names |= set(DEF.findall(path.read_text(encoding="utf-8", errors="ignore")))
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


def test_model_sources_cite_only_tests_that_exist():
    sources = list((ROOT / "model_zoo").rglob("*.py"))
    assert sources, "no model sources found: the guard would pass vacuously"
    assert dangling_citations(sources, _defined_tests()) == {}


def test_the_guard_reports_a_citation_of_a_removed_test(tmp_path):
    src = tmp_path / "x.py"
    src.write_text("# see `test_was_removed_long_ago` and `test_still_here`\n")
    assert dangling_citations([src], {"test_still_here"}, root=tmp_path) == {
        "x.py": ["test_was_removed_long_ago"]
    }

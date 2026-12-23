"""No template reaches a loader the backend's upload scan refuses as a hub fetch.

The backend's upload scan refuses a model file that reaches a hub or URL loader, and
publishes the names it refuses in ``contracts/upload_scan.v1.json``. The name tables are
vendored in ``tests/contracts/tracebloc_backend/hub_loader_refusal.v1.json`` by
``tools/contract_copies.py``, so the zoo is held to the scan's own list, not to a copy
of it written here.

Each table is read as the scan states it, and some more broadly, which is the safe
direction. As the scan does, a name is followed through an import alias and through a
variable bound to it by plain assignment (``h = torch.hub``, ``g = getattr``), however
long the chain. A name bound more than once stands for every binding, wherever it is
in the file, so a refused binding is never hidden by a harmless one. A reach built any
other way (a call's return value, a container) is not followed.

- ``method_names``, ``fetch_sink_names``: the name in any position (attribute, bare
  name, import, definition, keyword, or a string literal outside a docstring), on any
  receiver.
- ``calls``, ``call_prefixes``: a reference whose resolved dotted name is one of them,
  called or not.
- ``library_loader_names``: a reference resolving to ``<package>.….<loader>``, or a
  ``from <package>… import <loader>``.
- ``getattr_sink_names`` on ``getattr_receiver_roots``: ``getattr(X, "<sink>")`` (or a
  name bound to ``getattr``) or ``X.__getattribute__("<sink>")`` with ``X`` under a root.

Which factory arguments fetch weights is not published, so it is not read here; the
zoo's own guards hold that (the contracts README names them).
"""

from __future__ import annotations

import ast
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"
CONTRACT = (
    ROOT / "tests" / "contracts" / "tracebloc_backend" / "hub_loader_refusal.v1.json"
)
RULE = json.loads(CONTRACT.read_text())
TEMPLATES = sorted(ZOO.rglob("*.py"))


def _docstrings(tree: ast.AST) -> set[int]:
    out = set()
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                out.add(id(first.value))
    return out


GETATTR = "getattr"


def _assignments(tree: ast.AST):
    """``(target name, value)`` for each plain assignment of one value to a name."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    yield target.id, node.value
        elif (
            isinstance(node, (ast.AnnAssign, ast.NamedExpr))
            and node.value is not None
            and isinstance(node.target, ast.Name)
        ):
            yield node.target.id, node.value


def _bound_names(tree: ast.AST) -> dict[str, set[str]]:
    """Each name an import or a plain assignment binds, mapped to every dotted name it
    is bound to; a name bound to the builtin ``getattr`` stands for ``getattr``."""
    bound: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                name = a.asname or a.name.split(".", 1)[0]
                bound.setdefault(name, set()).add(a.name if a.asname else name)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                bound.setdefault(a.asname or a.name, set()).add(
                    f"{node.module}.{a.name}"
                )
    assigned = list(_assignments(tree))
    # A chain (a = torch; b = a.hub) resolves one link per pass, so one pass per
    # assignment reaches every chain; the cap ends a self-reference (a = a.x).
    for _ in range(len(assigned) + 1):
        changed = False
        for name, value in assigned:
            if (
                isinstance(value, ast.Name)
                and value.id == GETATTR
                and value.id not in bound
            ):
                targets = {GETATTR}
            else:
                targets = _dotted(value, bound)
            if not targets <= bound.get(name, set()):
                bound.setdefault(name, set()).update(targets)
                changed = True
        if not changed:
            break
    return bound


def _dotted(node: ast.AST, bound: dict[str, set[str]]) -> set[str]:
    """Every dotted name *node* may stand for; empty when it is not import-rooted."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in bound:
        return set()
    return {".".join([base, *reversed(parts)]) for base in bound[node.id]}


def _identifier(node: ast.AST, docstrings: set[int]) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.alias):
        return node.name.rsplit(".", 1)[-1]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.keyword):
        return node.arg
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ):
        return node.value.rsplit(".", 1)[-1]
    return None


def _is_loader(dotted: str, rule: dict) -> bool:
    root, _, rest = dotted.partition(".")
    return bool(rest) and dotted.rsplit(".", 1)[-1] in rule["library_loader_names"].get(
        root, ()
    )


def hub_findings(source: str, rule: dict = RULE) -> list[str]:
    """Every place *source* reaches a name the scan refuses. Empty means clean."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as e:
        return [
            f"not parseable ({e}), so it cannot be shown free of the scan's hub names"
        ]
    docstrings, bound = _docstrings(tree), _bound_names(tree)
    anywhere = set(rule["method_names"]) | set(rule["fetch_sink_names"])
    calls, prefixes = set(rule["calls"]), tuple(rule["call_prefixes"])
    roots, sinks = set(rule["getattr_receiver_roots"]), set(rule["getattr_sink_names"])
    found = []

    def note(node: ast.AST, what: str) -> None:
        found.append(f"line {getattr(node, 'lineno', '?')}: {what}")

    for node in ast.walk(tree):
        name = _identifier(node, docstrings)
        if name in anywhere:
            note(node, f"names {name}")
        if isinstance(node, (ast.Name, ast.Attribute)):
            for dotted in sorted(_dotted(node, bound)):
                if dotted in calls or dotted.startswith(prefixes):
                    note(node, f"reaches {dotted}")
                elif _is_loader(dotted, rule):
                    note(node, f"reaches the loader {dotted}")
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                dotted = f"{node.module}.{a.name}"
                if (
                    dotted in calls
                    or dotted.startswith(prefixes)
                    or _is_loader(dotted, rule)
                ):
                    note(node, f"imports {dotted}")
        elif isinstance(node, ast.Call) and len(node.args) >= 1:
            func, args = node.func, node.args
            is_getattr = isinstance(func, ast.Name) and (
                func.id == GETATTR
                and func.id not in bound
                or GETATTR in bound.get(func.id, ())
            )
            if is_getattr and len(args) >= 2:
                receiver, attr = args[0], args[1]
            elif isinstance(func, ast.Attribute) and func.attr == "__getattribute__":
                receiver, attr = func.value, args[0]
            else:
                continue
            for dotted in sorted(_dotted(receiver, bound)):
                if (
                    dotted.split(".", 1)[0] in roots
                    and isinstance(attr, ast.Constant)
                    and attr.value in sinks
                ):
                    note(node, f"looks up {dotted}.{attr.value}")
    return found


def test_the_rule_and_the_roster_are_not_empty() -> None:
    """A control: an empty table or an empty glob would pass every template vacuously."""
    for table in (
        "method_names",
        "calls",
        "call_prefixes",
        "fetch_sink_names",
        "getattr_sink_names",
        "getattr_receiver_roots",
    ):
        assert RULE[table], f"{CONTRACT.name} has an empty {table}"
    assert RULE["library_loader_names"]
    assert len(TEMPLATES) > 100


RULE_FIXTURE = {
    "method_names": ["fetch_me"],
    "fetch_sink_names": ["sink"],
    "calls": ["lib.zz.get"],
    "call_prefixes": ["lib.hubby."],
    "getattr_sink_names": ["load"],
    "getattr_receiver_roots": ["lib"],
    "library_loader_names": {"lib": ["read_file"]},
}

REFUSED = {
    "any receiver's method": "model.fetch_me('x')\n",
    "a method by reflection": "f = getattr(m, 'fetch_me')\n",
    "a sink imported": "from other import sink\n",
    "a sink named as a keyword": "build(sink=1)\n",
    "a sink defined": "def sink():\n    pass\n",
    "a published call": "import lib\nlib.zz.get()\n",
    "a call through an alias": "import lib.zz as Z\nZ.get()\n",
    "a call bound, not called": "from lib import zz\nfn = zz.get\n",
    "a call under a prefix": "import lib\nlib.hubby.anything(1)\n",
    "a prefix imported from": "from lib.hubby import anything\n",
    "a loader": "import lib\nlib.io.read_file('w')\n",
    "a loader imported": "from lib.io import read_file\n",
    "a sink looked up on a root": "import lib\ngetattr(lib.models, 'load')\n",
    "a sink by __getattribute__": "import lib as L\nL.__getattribute__('load')\n",
    "an unparseable file": "def (:\n",
    "a module bound to a variable": "import lib\nh = lib.hubby\nh.anything()\n",
    "a loader through a variable": "import lib\nio = lib.io\nio.read_file('w')\n",
    "a chain of variables": "import lib\na = lib\nb = a.zz\nb.get()\n",
    "a call bound by an annotated assignment": "import lib\nfn: object = lib.zz.get\n",
    "a call bound by a walrus": "import lib\nif h := lib.hubby:\n    h.anything()\n",
    "getattr through an alias": "import lib\ng = getattr\ng(lib, 'load')\n",
    "a root through a variable, then getattr": "import lib\nm = lib.models\ngetattr(m, 'load')\n",
    "a hub binding after a harmless one": "import lib, other\nh = other.safe\nh = lib.hubby\nh.anything()\n",
    "a hub binding under an import of the same name": "import lib\nimport other as h\nh = lib.hubby\nh.anything()\n",
    "a hub import overwritten by a later import": "import lib.hubby as h\nimport other as h\nh.anything()\n",
    "getattr bound beside another value": "import lib, other\ng = other.f\ng = getattr\ng(lib, 'load')\n",
}

ADMITTED = {
    "the name in a docstring": '"""Never call fetch_me or sink."""\n',
    "the name in a comment": "x = 1  # fetch_me\n",
    "an unpublished call": "import lib\nlib.zz.put()\n",
    "a loader name on another package": "import other\nother.read_file('w')\n",
    "a getattr sink off the roots": "import other\ngetattr(other, 'load')\n",
    "a getattr of another name": "import lib\ngetattr(lib, 'save')\n",
    "a local variable named like a call": "get = 1\nzz = get\n",
    "a variable bound to another package": "import other\nh = other.hubby\nh.anything()\n",
    "a shadowed getattr": "from mymod import getattr\nimport lib\ngetattr(lib, 'load')\n",
    "a self-referencing variable": "import other\na = other\na = a.x\na.y()\n",
}


@pytest.mark.parametrize("source", REFUSED.values(), ids=REFUSED.keys())
def test_the_walk_refuses_each_way_a_name_is_reached(source: str) -> None:
    assert hub_findings(source, RULE_FIXTURE), source


@pytest.mark.parametrize("source", ADMITTED.values(), ids=ADMITTED.keys())
def test_the_walk_admits_what_the_names_do_not_cover(source: str) -> None:
    assert hub_findings(source, RULE_FIXTURE) == [], source


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: str(p.relative_to(ZOO)))
def test_template_reaches_no_name_the_upload_scan_refuses(path: pathlib.Path) -> None:
    findings = hub_findings(path.read_text(encoding="utf-8"))
    assert not findings, (
        f"{path.relative_to(ROOT)} reaches a hub or URL loader the backend's upload scan "
        f"refuses ({CONTRACT.relative_to(ROOT)}), so its upload is refused:\n"
        + "\n".join(findings)
    )

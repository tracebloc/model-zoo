"""Which dotted names a name in a template may stand for, for the upload-scan walks.

The backend's upload scan follows a name through an import alias and through a
variable bound to it, so ``tests/test_upload_scan_hub_refusal.py`` and
``tests/test_upload_import_allowlist.py`` both resolve names the same way. One copy,
because a copy that kept fewer bindings would pass a template the scan refuses.
"""

from __future__ import annotations

import ast

GETATTR = "getattr"


def assignments(tree: ast.AST):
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


def bound_names(tree: ast.AST) -> dict[str, set[str]]:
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
    assigned = list(assignments(tree))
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
                targets = dotted(value, bound)
            if not targets <= bound.get(name, set()):
                bound.setdefault(name, set()).update(targets)
                changed = True
        if not changed:
            break
    return bound


def dotted(node: ast.AST, bound: dict[str, set[str]]) -> set[str]:
    """Every dotted name *node* may stand for; empty when it is not import-rooted."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in bound:
        return set()
    return {".".join([base, *reversed(parts)]) for base in bound[node.id]}

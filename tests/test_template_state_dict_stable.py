"""A template's ``state_dict()`` must not change when it first runs forward.

The averaging service builds a template's architecture with ``MyModel()`` and no
forward pass, then places every parameter an edge submits by name. A template that
creates a layer on its first forward pass (DSNT built ``coords_fc`` that way) gives
the edge keys the service's copy does not have, and averaging refuses the weights
for good: ``submitted parameter 'coords_fc.bias', which the model architecture does
not have``.

Two guards: a static scan of every template for a parameter created outside
``__init__``, and a build / forward / compare run of the DSNT template.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"

# Calls that create a parameter or buffer; a ``self.<name> = <one of these>(...)``
# in any method but ``__init__`` makes the ``state_dict()`` depend on what ran first.
_CREATORS = ("nn.", "Parameter", "register_parameter", "register_buffer")


def late_parameters(source: str) -> list[str]:
    """``Class.method:line`` for every layer or parameter assigned outside ``__init__``."""
    found = []
    for cls in (n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ClassDef)):
        for method in (m for m in cls.body if isinstance(m, ast.FunctionDef)):
            if method.name == "__init__":
                continue
            for node in ast.walk(method):
                if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
                    continue
                made = ast.unparse(node.value.func)
                targets_self = any(
                    isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "self"
                    for t in node.targets
                )
                if targets_self and any(made.startswith(c) or c in made for c in _CREATORS):
                    found.append(f"{cls.name}.{method.name}:{node.lineno}")
    return found


def _templates() -> list[pathlib.Path]:
    return sorted(p for p in ZOO.rglob("*.py") if "pytorch" in p.parts)


@pytest.mark.parametrize("path", _templates(), ids=lambda p: str(p.relative_to(ZOO)))
def test_no_layer_is_created_outside_init(path: pathlib.Path) -> None:
    late = late_parameters(path.read_text(encoding="utf-8"))
    assert not late, (
        f"{path.relative_to(ZOO)}: layers or parameters created outside __init__ {late}: "
        "the averaging service builds the model with no forward pass and refuses these keys"
    )


def test_scan_names_a_lazily_built_layer() -> None:
    """The scan itself: it must flag the DSNT shape, and pass an __init__-built layer."""
    lazy = (
        "class M(nn.Module):\n"
        "    def __init__(self):\n"
        "        self.fc = None\n"
        "    def forward(self, x):\n"
        "        self.fc = nn.Linear(4, 2)\n"
        "        return self.fc(x)\n"
    )
    assert late_parameters(lazy) == ["M.forward:5"]
    eager = lazy.replace("self.fc = None", "self.fc = nn.Linear(4, 2)").replace(
        "        self.fc = nn.Linear(4, 2)\n        return", "        return"
    )
    assert late_parameters(eager) == []


def test_dsnt_state_dict_is_the_same_before_and_after_forward() -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    path = ZOO / "keypoint_detection" / "pytorch" / "dsnt.py"
    spec = importlib.util.spec_from_file_location("dsnt_state_dict", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    model = module.KeypointDetectionModel()
    before = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    assert "coords_fc.weight" in before and "coords_fc.bias" in before
    size = module.image_size
    out = model(torch.rand(2, 3, size, size))
    assert out.shape == (2, module.num_feature_points, 3)
    after = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    assert after == before

# mutates: tools/build_index.py
"""Mutation rows for ``tools/build_index.py``.

Each row starts from a copy of the REAL ``model_zoo/``, asserts ``--check`` passes on
it, makes one change, asserts the change applied, and asserts what the tool then says:
its error, or ``stale`` and the one field that differs.

No framework is importable for the tool here, as in the weekly run, so ``params`` is
carried from the committed index; ``averageable`` is judged with a recorded scikit-learn.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import shutil
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Named by its repo-relative path: the mutation-coverage gate reads the literal path.
TOOL = "tools/build_index.py"

RESNET = "image_classification/pytorch/resnet_18"
LSTM = "time_series_forecasting/pytorch/lstm"
LOGISTIC = "tabular_classification/sklearn/logistic_regression"
STALE = "model_zoo/index.v1.json is stale. Run: python tools/build_index.py\n"
CURRENT = "model_zoo/index.v1.json is up to date.\n"


@pytest.fixture
def tool(tmp_path, monkeypatch, capsys):
    """The tool on a copy of the real zoo, with a check that passes."""
    shutil.copytree(ROOT / "model_zoo", tmp_path / "model_zoo")
    (tmp_path / "tools").mkdir()
    shutil.copy(ROOT / TOOL, tmp_path / TOOL)
    spec = importlib.util.spec_from_file_location("build_index_rows_tool", tmp_path / TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_importable", lambda name: False)
    # It shuts the network for its whole process, which here is the test session's.
    monkeypatch.setattr(module, "_offline", lambda: None)
    assert module.main(["--check"]) == 0
    assert capsys.readouterr().out == CURRENT
    return module


def rewrite(tool, template, old, new):
    path = tool.MODEL_ROOT / f"{template}.py"
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"{template}.py holds {old!r} {text.count(old)} times"
    path.write_text(text.replace(old, new), encoding="utf-8")
    assert new in path.read_text(encoding="utf-8")


def differences(tool):
    """``{(id, field): (committed, built)}``, a row on one side only under field None."""
    old = tool.load_committed()
    new = {row["id"]: row for row in tool.build()[0]["templates"]}
    found = {(i, None): (i in old, i in new) for i in old.keys() ^ new.keys()}
    for i in old.keys() & new.keys():
        for field in old[i].keys() | new[i].keys():
            if old[i].get(field) != new[i].get(field):
                found[i, field] = (old[i].get(field), new[i].get(field))
    return found


def assert_stale(tool, capsys, expected):
    assert tool.main(["--check"]) == 1
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err.endswith(STALE)
    assert differences(tool) == expected


def test_row_a_changed_batch_size_is_stale(tool, capsys):
    batch = tool.load_committed()[RESNET]["batch"]
    rewrite(tool, RESNET, f"batch_size = {batch}\n", f"batch_size = {batch + 1}\n")
    assert_stale(tool, capsys, {(RESNET, "batch"): (batch, batch + 1)})


def test_row_a_changed_look_back_is_stale(tool, capsys):
    rewrite(tool, LSTM, "sequence_length = 60\n", "sequence_length = 90\n")
    assert_stale(
        tool,
        capsys,
        {
            (LSTM, "forecast_window"): (
                {"sequence_length": 60, "forecast_horizon": 1},
                {"sequence_length": 90, "forecast_horizon": 1},
            )
        },
    )


def test_row_a_deleted_template_is_stale(tool, capsys):
    path = tool.MODEL_ROOT / f"{RESNET}.py"
    path.unlink()
    assert not path.exists()
    assert_stale(tool, capsys, {(RESNET, None): (True, False)})


def test_row_a_label_edited_in_the_index_is_stale(tool, capsys):
    text = tool.INDEX_PATH.read_text(encoding="utf-8")
    assert text.count('"label": "ResNet 18"') == 1
    tool.INDEX_PATH.write_text(text.replace('"label": "ResNet 18"', '"label": "ResNet"'))
    assert tool.load_committed()[RESNET]["label"] == "ResNet"
    assert_stale(tool, capsys, {(RESNET, "label"): ("ResNet", "ResNet 18")})


def test_row_a_folder_template_is_uploaded_as_its_zip(tool, capsys):
    folder = "object_detection/pytorch/yolo_v8"
    text = tool.INDEX_PATH.read_text(encoding="utf-8")
    assert text.count(f'"{folder}.zip"') == 1
    tool.INDEX_PATH.write_text(text.replace(f'"{folder}.zip"', f'"{folder}/model.py"'))
    assert f'"{folder}/model.py"' in tool.INDEX_PATH.read_text(encoding="utf-8")
    assert_stale(
        tool,
        capsys,
        {(f"{folder}/model", "upload"): (f"{folder}/model.py", f"{folder}.zip")},
    )


@pytest.mark.parametrize(
    ("template", "old", "new", "error"),
    [
        (
            RESNET,
            'framework = "pytorch"\n',
            'framework = "tensorflow"\n',
            f"{RESNET}.py: framework 'tensorflow' is not one the zoo knows",
        ),
        (
            RESNET,
            'category = "image_classification"\n',
            'category = str("image_classification")\n',
            f"{RESNET}.py: `category` must be a string literal",
        ),
        (
            LOGISTIC,
            "batch_size = 4\n",
            "batch_size = int('4')\n",
            f"{LOGISTIC}.py: `batch_size` must be a positive int literal, got None",
        ),
        (
            LOGISTIC,
            "batch_size = 4\n",
            "batch_size = 0\n",
            f"{LOGISTIC}.py: `batch_size` must be a positive int literal, got 0",
        ),
        (
            LOGISTIC,
            "batch_size = 4\n",
            "batch_size = True\n",
            f"{LOGISTIC}.py: `batch_size` must be a positive int literal, got True",
        ),
        (
            LOGISTIC,
            'model_type = "linear"\n',
            "model_type = 1\n",
            f"{LOGISTIC}.py: `model_type` must be a string literal",
        ),
        (
            LSTM,
            "forecast_horizon = 1\n",
            "forecast_horizon = 0\n",
            f"{LSTM}.py: `forecast_horizon` must be a positive int literal, got 0",
        ),
    ],
    ids=["framework", "category", "batch-computed", "batch-zero", "batch-bool",
         "model-type", "horizon"],
)
def test_row_a_declaration_the_index_cannot_read_is_named(tool, template, old, new, error):
    rewrite(tool, template, old, new)
    with pytest.raises(ValueError, match=f"^{re.escape(error)}$"):
        tool.main(["--check"])


def test_row_an_unlisted_id_with_no_template_is_named(tool, monkeypatch):
    victim = RESNET
    monkeypatch.setattr(tool, "UNLISTED", {victim: "why"})
    path = tool.MODEL_ROOT / f"{victim}.py"
    path.unlink()
    assert not path.exists()
    with pytest.raises(ValueError, match=rf"^UNLISTED names no template: {victim}$"):
        tool.main(["--check"])


def test_row_an_unlisted_template_taken_off_the_list_needs_a_row(tool, monkeypatch):
    victim = RESNET
    index = json.loads(tool.INDEX_PATH.read_text(encoding="utf-8"))
    index["templates"] = [row for row in index["templates"] if row["id"] != victim]
    tool.INDEX_PATH.write_text(json.dumps(index), encoding="utf-8")
    monkeypatch.setattr(tool, "UNLISTED", {victim: "why"})
    assert victim not in {tool.template_id(path) for path, _ in tool.listed(tool.discover())}
    monkeypatch.setattr(tool, "UNLISTED", {})
    assert (tool.MODEL_ROOT / f"{victim}.py").is_file()
    with pytest.raises(RuntimeError, match=rf"^{victim} is new and needs pytorch "):
        tool.main(["--check"])


def test_row_a_new_template_this_environment_cannot_build_is_refused(tool):
    new = f"{RESNET}_twin"
    shutil.copy(tool.MODEL_ROOT / f"{RESNET}.py", tool.MODEL_ROOT / f"{new}.py")
    assert (tool.MODEL_ROOT / f"{new}.py").is_file() and new not in tool.load_committed()
    with pytest.raises(RuntimeError, match=rf"^{new} is new and needs pytorch "):
        tool.main(["--check"])


def test_row_two_templates_of_one_label_in_a_task_are_named(tool):
    """A folder template beside a file of the same name, both already in the index."""
    twin = f"{RESNET}/model"
    (tool.MODEL_ROOT / RESNET).mkdir()
    shutil.copy(tool.MODEL_ROOT / f"{RESNET}.py", tool.MODEL_ROOT / f"{twin}.py")
    index = json.loads(tool.INDEX_PATH.read_text(encoding="utf-8"))
    index["templates"].append({**tool.load_committed()[RESNET], "id": twin})
    tool.INDEX_PATH.write_text(json.dumps(index), encoding="utf-8")
    assert twin in tool.load_committed()
    error = (
        rf"^{RESNET} and {twin} are both labelled 'ResNet 18 \(PyTorch\)' "
        "in one task: rename one template$"
    )
    with pytest.raises(ValueError, match=error):
        tool.main(["--check"])


# --- averageable, with a recorded scikit-learn --------------------------------


class Pipeline:
    def __init__(self, steps):
        self.steps = steps


def _estimator(name):
    return type(name, (), {"__init__": lambda self, **kwargs: None})


@pytest.fixture
def recorded_sklearn(tool, monkeypatch):
    """The names ``logistic_regression.py`` and its mutation import, and nothing else."""
    contents = {
        "sklearn": {},
        "sklearn.pipeline": {"Pipeline": Pipeline},
        "sklearn.impute": {"SimpleImputer": _estimator("SimpleImputer")},
        "sklearn.linear_model": {"LogisticRegression": _estimator("LogisticRegression")},
        "sklearn.tree": {"DecisionTreeClassifier": _estimator("DecisionTreeClassifier")},
    }
    for name, attributes in contents.items():
        module = types.ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(tool, "_importable", contents.__contains__)
    real = tool.can_build
    monkeypatch.setattr(
        tool, "can_build", lambda path, fw: tool.template_id(path) == LOGISTIC and real(path, fw)
    )
    assert tool.load_committed()[LOGISTIC]["averageable"] is True
    assert differences(tool) == {}


def test_row_an_estimator_the_merge_cannot_combine_is_stale(tool, capsys, recorded_sklearn):
    path = tool.MODEL_ROOT / f"{LOGISTIC}.py"
    text = path.read_text(encoding="utf-8")
    broken = text.replace("sklearn.linear_model", "sklearn.tree").replace(
        "LogisticRegression", "DecisionTreeClassifier"
    )
    assert broken != text
    path.write_text(broken, encoding="utf-8")
    assert_stale(tool, capsys, {(LOGISTIC, "averageable"): (True, False)})


def test_row_a_template_with_no_entry_point_is_named(tool, recorded_sklearn):
    rewrite(tool, LOGISTIC, 'main_method = "MyModel"\n', 'main_method = "Model"\n')
    error = f"^{LOGISTIC}: could not be indexed: .*{LOGISTIC}.py: no main_class/main_method"
    with pytest.raises(RuntimeError, match=error):
        tool.main(["--check"])

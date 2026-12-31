"""``model_zoo/index.v1.json`` is what ``tools/build_index.py`` builds, byte for byte.

The index is committed so a consumer can list the zoo without importing it,
which makes it a second copy of facts the templates own: a template's
``batch_size``, its architecture (its parameter count), its estimator (whether
it averages across edges). This test is what keeps the copy honest. It
regenerates the index and fails on any difference, so a PR that moves one of
those facts has to carry the index change with it.

Each CI job recomputes the rows its framework can build and carries the rest
from the committed file (see the builder's docstring). The static fields --
id, upload, category, framework, model_type, label, batch, forecast_window -- and the set of templates
are checked in every job.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "build_index", ROOT / "tools" / "build_index.py"
)
build_index = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_index)


def _diff(committed: dict, built: dict) -> list[str]:
    old = {row["id"]: row for row in committed["templates"]}
    new = {row["id"]: row for row in built["templates"]}
    lines = [f"  missing from the index: {i}" for i in sorted(new.keys() - old.keys())]
    lines += [f"  no longer a template: {i}" for i in sorted(old.keys() - new.keys())]
    for i in sorted(old.keys() & new.keys()):
        for field in sorted(old[i].keys() | new[i].keys()):
            if old[i].get(field) != new[i].get(field):
                lines.append(
                    f"  {i}: {field} is {old[i].get(field)!r} in the index, "
                    f"{new[i].get(field)!r} in the template"
                )
    return lines


def test_the_committed_index_is_current() -> None:
    assert build_index.INDEX_PATH.is_file(), (
        "model_zoo/index.v1.json is missing. Run: python tools/build_index.py"
    )
    text = build_index.INDEX_PATH.read_text()
    committed = json.loads(text)
    built, _carried = build_index.build(
        {row["id"]: row for row in committed["templates"]}
    )
    if build_index.render(built) != text:
        detail = _diff(committed, built) or ["  (formatting or row order only)"]
        pytest.fail(
            "model_zoo/index.v1.json is stale. Run `python tools/build_index.py` "
            "and commit the result.\n" + "\n".join(detail)
        )


def test_the_index_has_one_row_per_template_with_every_field() -> None:
    index = json.loads(build_index.INDEX_PATH.read_text())
    assert index["version"] == build_index.INDEX_VERSION
    ids = [row["id"] for row in index["templates"]]
    assert ids == sorted(ids) and len(ids) == len(set(ids))
    assert len(ids) == len(build_index.listed(build_index.discover()))
    fields = {"id", "upload", "category", "framework", "model_type", "label", "batch"}
    fields |= {"forecast_window"}
    for row in index["templates"]:
        assert set(row) == fields | {"params", "averageable"}, row["id"]
        assert isinstance(row["averageable"], bool), row["id"]
        if row["category"] == build_index.FORECASTING:
            window = row["forecast_window"]
            assert set(window) == {"sequence_length", "forecast_horizon"}, row["id"]
            assert all(type(v) is int and v > 0 for v in window.values()), row["id"]
        else:
            assert row["forecast_window"] is None, row["id"]
        if row["framework"] == "pytorch":
            assert type(row["params"]) is int and row["params"] > 0, row["id"]
            assert row["averageable"] is True, row["id"]
        else:
            assert row["params"] is None, row["id"]


def test_an_unlisted_template_stays_in_the_zoo_without_a_row() -> None:
    found = {build_index.template_id(path) for path, _ in build_index.discover()}
    ids = {row["id"] for row in json.loads(build_index.INDEX_PATH.read_text())["templates"]}
    assert build_index.UNLISTED
    assert build_index.UNLISTED.keys() <= found
    assert ids == found - build_index.UNLISTED.keys()


def test_an_unlisted_id_that_is_no_template_is_refused(monkeypatch) -> None:
    monkeypatch.setitem(build_index.UNLISTED, "semantic_segmentation/pytorch/gone", "x")
    with pytest.raises(ValueError, match="names no template: semantic_segmentation/pytorch/gone"):
        build_index.listed(build_index.discover())


def test_every_averageable_estimator_resolves() -> None:
    """A misspelt entry would silently drop a family from the allowlist, and
    every template using it would read as not averageable."""
    missing = []
    for framework, entries in build_index.AVERAGEABLE_ESTIMATORS.items():
        for module_name, cls_name in entries:
            # Absent here (another framework job) or unloadable (a native
            # library without its runtime): the builder skips it too.
            if not build_index._importable(module_name):
                continue
            module = importlib.import_module(module_name)
            if getattr(module, cls_name, None) is None:
                missing.append(f"{framework}: {module_name}.{cls_name}")
    assert not missing, "not found in the installed library:\n" + "\n".join(missing)


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("resnet_18", "ResNet 18"),
        ("faster_rcnn_mobilenet_320", "Faster R-CNN MobileNet 320"),
        ("efficientdet_d0", "EfficientDet D0"),
        ("logistic_regression", "Logistic Regression"),
        ("yolov8_s", "YOLOv8 S"),
        ("qwen2_5_0_5b", "Qwen2.5 0.5B"),
        ("lenet", "LeNet style CNN"),
        ("sapiens", "ViT-MAE Base (pose)"),
        ("hrnet_heatmap", "HRNet Heatmap small"),
        ("hrnet", "HRNet"),
    ],
)
def test_label_for(name: str, label: str) -> None:
    assert build_index.label_for(name) == label


def test_a_name_given_by_id_is_that_template_alone() -> None:
    """Two tasks have an ``hrnet``; only the keypoint one is the small network."""
    index = json.loads(build_index.INDEX_PATH.read_text())
    labels = {row["id"]: row["label"] for row in index["templates"]}
    assert labels["keypoint_detection/pytorch/hrnet"] == "HRNet small"
    assert labels["semantic_segmentation/pytorch/hrnet"] == "HRNet"


def test_no_two_templates_in_one_task_share_a_label() -> None:
    """A picker lists one task's templates by label: two equal labels there
    cannot be told apart."""
    index = json.loads(build_index.INDEX_PATH.read_text())
    seen: dict[tuple[str, str], str] = {}
    shared = []
    for row in index["templates"]:
        key = (row["category"], row["label"])
        if key in seen:
            shared.append(f"{seen[key]} and {row['id']}: {row['label']!r}")
        seen[key] = row["id"]
    assert not shared, "labels shared within a task:\n" + "\n".join(shared)


def test_every_framework_has_a_label() -> None:
    assert set(build_index.FRAMEWORK_LABELS) == set(build_index.FRAMEWORK_IMPORT_NAME)


def _row(id_: str, framework: str, label: str, category: str = "task") -> dict:
    return {"id": id_, "category": category, "framework": framework, "label": label}


def test_a_shared_label_names_each_library() -> None:
    rows = [
        _row("task/lifelines/cox_ph", "lifelines", "Cox PH"),
        _row("task/scikit_survival/cox_ph", "scikit_survival", "Cox PH"),
        _row("task/pytorch/deepsurv", "pytorch", "DeepSurv"),
        _row("other/pytorch/cox_ph", "pytorch", "Cox PH", category="other"),
    ]
    build_index.distinct_labels(rows)
    assert [row["label"] for row in rows] == [
        "Cox PH (lifelines)",
        "Cox PH (scikit-survival)",
        "DeepSurv",
        "Cox PH",
    ]


def test_a_label_the_library_cannot_separate_is_refused() -> None:
    rows = [
        _row("task/pytorch/mlp", "pytorch", "MLP"),
        _row("task/pytorch/mlp/model", "pytorch", "MLP"),
    ]
    with pytest.raises(ValueError, match="both labelled 'MLP \\(PyTorch\\)'"):
        build_index.distinct_labels(rows)


def test_a_packaged_template_is_named_by_its_directory() -> None:
    rel = pathlib.PurePosixPath("object_detection/pytorch/yolo_v8/model.py")
    assert build_index.template_name(rel) == "yolo_v8"
    assert build_index.template_name(
        pathlib.PurePosixPath("image_classification/pytorch/resnet_18.py")
    ) == "resnet_18"


def test_sdk_scratch_copies_are_not_templates(tmp_path: pathlib.Path) -> None:
    """``upload_model()`` leaves a gitignored ``tmpmodel_<name>/`` copy beside a
    template; it must not become a row a CI clone does not have."""
    template = 'framework = "sklearn"\ncategory = "tabular_regression"\n'
    real = tmp_path / "tabular_regression" / "sklearn" / "ridge.py"
    real.parent.mkdir(parents=True)
    real.write_text(template)
    scratch = tmp_path / "tabular_regression" / "sklearn" / "tmpmodel_ridge" / "ridge.py"
    scratch.parent.mkdir()
    scratch.write_text(template)
    assert [path for path, _ in build_index.discover(tmp_path)] == [real]


def test_every_upload_path_is_a_committed_file() -> None:
    # ``upload`` is what a user who cloned the zoo passes to ``upload_model``.
    # A folder template's is its zip (tools/build_folder_zips.py), and a row
    # pointing at a file the clone does not have is the failure this field
    # exists to prevent.
    index = json.loads(build_index.INDEX_PATH.read_text())
    missing = [
        row["upload"]
        for row in index["templates"]
        if not (build_index.MODEL_ROOT / row["upload"]).is_file()
    ]
    assert not missing, f"upload paths with no file under model_zoo/: {missing}"


_REWRITING_TEMPLATE = '''
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.{module} import {estimator}

framework = "sklearn"
category = "{category}"
main_method = "MyModel"
batch_size = 4
num_feature_points = 3
output_classes = 2


class Wrapper(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        self.model_ = Pipeline([("scale", StandardScaler()), ("model", {estimator}())])
        self.model_.fit(X, y)
        return self

    def __reduce_ex__(self, protocol):
        if hasattr(self, "model_"):
            return (Pipeline, (self.model_.steps,), self.model_.__getstate__())
        return super().__reduce_ex__(protocol)


def MyModel():
    return Wrapper()
'''


def _template(tmp_path, monkeypatch, **fields) -> tuple[pathlib.Path, dict]:
    path = tmp_path / "tabular_classification" / "sklearn" / "wrapper.py"
    path.parent.mkdir(parents=True)
    path.write_text(_REWRITING_TEMPLATE.format(**fields))
    monkeypatch.setattr(build_index, "MODEL_ROOT", tmp_path)
    return path, build_index._module_constants(path)


@pytest.mark.parametrize(
    ("module", "estimator", "averageable"),
    [
        ("linear_model", "LogisticRegression", True),
        ("tree", "DecisionTreeClassifier", False),
    ],
)
def test_a_template_that_rewrites_its_pickle_is_judged_by_what_it_uploads(
    tmp_path, monkeypatch, module, estimator, averageable
) -> None:
    # The unfitted Wrapper is on no allowlist; the trained run uploads the
    # Pipeline it pickles as, and that is what the federated merge sees.
    pytest.importorskip("sklearn")
    path, consts = _template(
        tmp_path,
        monkeypatch,
        module=module,
        estimator=estimator,
        category="tabular_classification",
    )
    assert build_index.is_averageable(path, consts) is averageable


def test_a_rewriting_template_that_cannot_be_fitted_is_not_judged(
    tmp_path, monkeypatch
) -> None:
    pytest.importorskip("sklearn")
    path, consts = _template(
        tmp_path,
        monkeypatch,
        module="linear_model",
        estimator="LogisticRegression",
        category="tabular_regression",
    )
    with pytest.raises(ValueError, match="rewrites its pickle"):
        build_index.is_averageable(path, consts)


class _ReduceEx:
    def __reduce_ex__(self, protocol):
        return (dict, ())


class _Reduce:
    def __reduce__(self):
        return (dict, ())


class _Registered:
    pass


class _Plain:
    pass


@pytest.mark.parametrize(
    ("estimator", "rewrites"),
    [(_ReduceEx(), True), (_Reduce(), True), (_Registered(), True), (_Plain(), False)],
    ids=["reduce_ex", "reduce", "copyreg", "plain"],
)
def test_rewrites_its_pickle(monkeypatch, estimator, rewrites) -> None:
    monkeypatch.setitem(
        build_index.copyreg.dispatch_table, _Registered, lambda obj: (dict, ())
    )
    assert build_index._rewrites_its_pickle(estimator) is rewrites


@pytest.mark.parametrize(
    ("declared", "error"),
    [
        ({"sequence_length": 60}, "`forecast_horizon` must be a positive int literal"),
        ({"sequence_length": 0, "forecast_horizon": 1}, "`sequence_length` must be"),
        ({"sequence_length": None, "forecast_horizon": 1}, "`sequence_length` must be"),
        ({"sequence_length": True, "forecast_horizon": 1}, "`sequence_length` must be"),
    ],
)
def test_a_forecaster_without_a_whole_window_is_refused(declared, error) -> None:
    consts = {"category": build_index.FORECASTING, **declared}
    with pytest.raises(ValueError, match=error):
        build_index.forecast_window(pathlib.PurePosixPath("f.py"), consts)


def test_the_forecast_window_is_the_templates_own() -> None:
    lstm = build_index.MODEL_ROOT / "time_series_forecasting" / "pytorch" / "lstm.py"
    consts = build_index._module_constants(lstm)
    window = build_index.forecast_window(pathlib.PurePosixPath("lstm.py"), consts)
    assert window == {
        "sequence_length": consts["sequence_length"],
        "forecast_horizon": consts["forecast_horizon"],
    }

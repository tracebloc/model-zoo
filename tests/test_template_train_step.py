"""Templates survive a few train steps: one per PyTorch category, and every
scikit-learn, scikit-survival and lifelines template fits.

``test_model_contract.py`` proves a template constructs; constructing is not
training. A template whose forward pass detaches its head, emits the wrong
shape for its category's loss, or produces a non-finite loss still constructs.
This file runs a few optimizer steps on tiny synthetic input for one
representative template per category and asserts that every step's loss is
finite, every trainable parameter receives a gradient and moves, and one
eval-mode forward pass returns the train-mode output shape, finite.

Each template's input shape and class count come from its own header
(``output_classes``, ``num_feature_points``, ``sequence_length``,
``forecast_horizon``, ``image_size``), so a header the platform rewrites is the
one under test. U-Net is the exception: it takes any multiple of 16, so it runs
at 64px rather than its declared size. Object detection has its own file,
``test_od_torchvision_family_train_step.py``.

The estimator half is derived from ``model_zoo/index.v1.json``: every
``sklearn``, ``scikit_survival`` and ``lifelines`` row fits a tiny planted table and
must learn it, so a new estimator template is covered the day it is indexed. It must
also score a row the same alone, in the table and after a pickle round trip; for
lifelines, ``test_lifelines_any_width.py`` holds that. The two
stability-selection templates are left to ``test_stability_selection.py``,
which fits them against planted features of its own (``FIT_ELSEWHERE``).
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ZOO = ROOT / "model_zoo"
INDEX = ZOO / "index.v1.json"
STEPS = 3


def _load(path: pathlib.Path):
    name = re.sub(r"\W", "_", f"train_step_{path.relative_to(ZOO)}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def _in_a_temporary_folder(tmp_path, monkeypatch) -> None:
    """CatBoost writes its logs into the working directory when it fits."""
    monkeypatch.chdir(tmp_path)


def _build(module):
    entry = getattr(module, "main_class", None) or module.main_method
    return getattr(module, entry)()


# Each batch builder takes (torch, module) and returns (inputs, target, loss_fn);
# inputs is a tuple passed positionally to the model.


def _image_classification(torch, m):
    size = m.image_size
    x = torch.rand(2, 3, size, size)
    y = torch.tensor([0, m.output_classes - 1])
    return (x,), y, torch.nn.functional.cross_entropy


def _semantic_segmentation(torch, m):
    # Any multiple of 16 is a valid U-Net input; 64 keeps the step to well under a second.
    x = torch.rand(2, 3, 64, 64)
    y = torch.randint(0, m.output_classes, (2, 64, 64))
    return (x,), y, torch.nn.functional.cross_entropy


def _text_classification(torch, m):
    n = max(4, m.output_classes)  # every class, the last included, appears in the batch
    ids = torch.randint(1, 1000, (n, m.sequence_length))
    mask = torch.ones_like(ids)
    mask[1, m.sequence_length // 2 :] = 0
    y = torch.arange(n) % m.output_classes
    return (ids, mask), y, torch.nn.functional.cross_entropy


def _tabular_classification(torch, m):
    n = max(8, m.output_classes)  # every class, the last included, appears in the batch
    x = torch.randn(n, m.num_feature_points)
    x[0, 0] = float("nan")  # the platform's tables carry missing values
    y = torch.arange(n) % m.output_classes
    return (x,), y, torch.nn.functional.cross_entropy


def _tabular_regression(torch, m):
    x = torch.randn(8, m.num_feature_points)
    x[0, 0] = float("nan")  # the platform's tables carry missing values
    return (x,), torch.randn(8, m.output_classes), torch.nn.functional.mse_loss


def _time_series_classification(torch, m):
    n = max(4, m.output_classes)  # every class, the last included, appears in the batch
    x = torch.randn(n, m.sequence_length, m.num_feature_points)
    x[1, m.sequence_length // 2 :] = 0.0  # zero post-padding, as the dataset emits it
    y = torch.arange(n) % m.output_classes
    return (x,), y, torch.nn.functional.cross_entropy


def _time_series_forecasting(torch, m):
    x = torch.randn(4, m.sequence_length, m.num_feature_points)
    y = torch.randn(4, m.forecast_horizon)
    return (x,), y, torch.nn.functional.mse_loss


#: One representative per category: the smallest template, so the whole file
#: adds seconds to the pytorch job.
TORCH_CASES = {
    "image_classification/pytorch/simple_cnn.py": _image_classification,
    "semantic_segmentation/pytorch/unet.py": _semantic_segmentation,
    "text_classification/pytorch/simple_text.py": _text_classification,
    "tabular_classification/pytorch/fcn.py": _tabular_classification,
    "tabular_regression/pytorch/fcn.py": _tabular_regression,
    "time_series_classification/pytorch/gru.py": _time_series_classification,
    "time_series_forecasting/pytorch/gru.py": _time_series_forecasting,
}

#: Estimator templates fitted by a test of their own, which checks more than this one.
FIT_ELSEWHERE = {
    "tabular_classification/sklearn/logistic_regression_stability": "tests/test_stability_selection.py",
    "tabular_classification/sklearn/random_forest_stability": "tests/test_stability_selection.py",
}


def _estimator_rows(framework: str, category: str) -> list[str]:
    """The ``upload`` path of every indexed template of a framework and category."""
    rows = json.loads(INDEX.read_text(encoding="utf-8"))["templates"]
    return sorted(
        r["upload"]
        for r in rows
        if r["framework"] == framework and r["category"] == category and r["id"] not in FIT_ELSEWHERE
    )


SKLEARN_CASES = _estimator_rows("sklearn", "tabular_classification")
SKLEARN_REGRESSION_CASES = _estimator_rows("sklearn", "tabular_regression")
SURVIVAL_CASES = _estimator_rows("scikit_survival", "time_to_event_prediction")
LIFELINES_CASES = _estimator_rows("lifelines", "time_to_event_prediction")
ESTIMATOR_CASES = [*SKLEARN_CASES, *SKLEARN_REGRESSION_CASES, *SURVIVAL_CASES, *LIFELINES_CASES]

#: Templates that cannot fit, or fit and learn nothing: each with its bug and
#: the error that shows it. Strict: one that starts passing goes red until its entry
#: is removed.
CANNOT_FIT = {
    # interpret-core 0.6.x hands ctypes a numpy.bool, which numpy 2.x refuses (#785).
    "tabular_classification/sklearn/ebm_classifier.py": ("ctypes.ArgumentError", "#785"),
    "tabular_regression/sklearn/ebm_regressor.py": ("ctypes.ArgumentError", "#785"),
    # A log-link Tweedie needs y >= 0; the engine z-scores the target by default (#786).
    "tabular_regression/sklearn/tweedie_regressor.py": ("ValueError", "#786"),
}


def _cases(rels: list[str]) -> list:
    import ctypes

    errors = {
        "ctypes.ArgumentError": ctypes.ArgumentError,
        "ValueError": ValueError,
        "AssertionError": AssertionError,
    }
    params = []
    for rel in rels:
        marks = []
        if rel in CANNOT_FIT:
            error, bug = CANNOT_FIT[rel]
            marks.append(pytest.mark.xfail(raises=errors[error], strict=True, reason=f"CANNOT_FIT, {bug}"))
        params.append(pytest.param(rel, id=rel, marks=marks))
    return params


def _assert_trains(torch, model, batch, name: str, optimizer_cls=None) -> None:
    """Run ``STEPS`` optimizer steps, then one eval forward pass.

    Factored out so the guard can be pointed at a model or optimizer known to
    break it, below. Every trainable parameter must receive a finite gradient
    and end the run changed: a detached or dead submodule fails here.
    """
    inputs, target, loss_fn = batch
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert params, f"{name}: no trainable parameters"
    before = {n: p.detach().clone() for n, p in params.items()}
    optimizer = (optimizer_cls or torch.optim.Adam)(params.values(), lr=1e-2)

    model.train()
    for _ in range(STEPS):
        optimizer.zero_grad()
        out = model(*inputs)
        if target.is_floating_point():
            # A regression loss broadcasts a mis-shaped output instead of raising.
            assert out.shape == target.shape, (
                f"{name}: output {tuple(out.shape)} vs target {tuple(target.shape)}"
            )
        loss = loss_fn(out, target)
        assert loss.ndim == 0, f"{name}: loss has shape {tuple(loss.shape)}"
        assert torch.isfinite(loss), f"{name}: loss is {loss.item()}"
        loss.backward()
        no_grad = sorted(n for n, p in params.items() if p.grad is None)
        assert not no_grad, f"{name}: parameters received no gradient: {no_grad[:5]}"
        bad = sorted(n for n, p in params.items() if not torch.isfinite(p.grad).all())
        assert not bad, f"{name}: non-finite gradients in {bad[:5]}"
        optimizer.step()

    unchanged = sorted(n for n, p in params.items() if torch.equal(p.detach(), before[n]))
    assert not unchanged, f"{name}: parameters did not move in {STEPS} steps: {unchanged[:5]}"

    model.eval()
    with torch.no_grad():
        pred = model(*inputs)
    assert pred.shape == out.shape, (
        f"{name}: eval output {tuple(pred.shape)} differs from train output {tuple(out.shape)}"
    )
    assert torch.isfinite(pred).all(), f"{name}: eval output is not finite"


def _assert_predictions_stable(model, x, predict, name: str) -> None:
    """A fitted estimator scores a row the same alone as in the table, and the same
    again after a round trip through pickle, which is how it is stored."""
    import pickle

    import numpy as np

    whole = np.asarray(predict(model, x), dtype=float)
    assert whole.shape[0] == len(x), f"{name}: {whole.shape} for {len(x)} rows"
    for i in (0, len(x) - 1):
        alone = np.asarray(predict(model, x[i : i + 1]), dtype=float)
        assert alone.shape == (1, *whole.shape[1:]), f"{name}: {alone.shape} for one row"
        assert np.allclose(alone[0], whole[i], rtol=1e-5, atol=1e-7), (
            f"{name}: row {i} scores {alone[0]} alone and {whole[i]} in the table"
        )
    again = np.asarray(predict(pickle.loads(pickle.dumps(model)), x), dtype=float)
    # Not bit for bit: a forest adds its trees up in the order its threads finish.
    assert np.allclose(again, whole, rtol=1e-9, atol=1e-12), (
        f"{name}: the pickled model predicts something else"
    )


def test_cases_name_one_template_per_category() -> None:
    """Guard the table: each entry exists, is a template, and sits in the
    category it is keyed under, so a rename cannot leave a case pointing nowhere."""
    for rel in [*TORCH_CASES, *SKLEARN_CASES, *SKLEARN_REGRESSION_CASES, *SURVIVAL_CASES]:
        path = ZOO / rel
        assert path.is_file(), f"{rel}: no such template"
        text = path.read_text(encoding="utf-8")
        declared = re.search(r'^category\s*=\s*["\'](\w+)["\']', text, re.MULTILINE)
        assert declared and declared.group(1) == rel.split("/")[0], (
            f"{rel}: declares category {declared and declared.group(1)!r}"
        )


def test_the_index_lists_every_estimator_family() -> None:
    """An empty derivation would parametrize nothing and pass; and an entry of
    ``FIT_ELSEWHERE`` must still name an indexed template its file fits."""
    assert SKLEARN_CASES and SKLEARN_REGRESSION_CASES and SURVIVAL_CASES and LIFELINES_CASES
    unknown = set(CANNOT_FIT) - set(ESTIMATOR_CASES)
    assert not unknown, f"CANNOT_FIT names templates no case fits: {sorted(unknown)}"
    rows = json.loads(INDEX.read_text(encoding="utf-8"))["templates"]
    left_out = [
        r["id"]
        for r in rows
        if r["framework"] in ("sklearn", "scikit_survival", "lifelines")
        and r["upload"] not in ESTIMATOR_CASES
        and r["id"] not in FIT_ELSEWHERE
    ]
    assert not left_out, f"no case fits these templates: {left_out}"
    ids = {r["id"] for r in rows}
    for template, test in FIT_ELSEWHERE.items():
        assert template in ids, f"FIT_ELSEWHERE names {template}, which the index does not list"
        assert template.split("/")[-1] in (ROOT / test).read_text(encoding="utf-8"), (
            f"{test} does not load {template}"
        )


def _skip_unless_selected(framework: str) -> None:
    selected = os.environ.get("MODEL_ZOO_FRAMEWORKS")
    if selected is not None and framework not in {s.strip() for s in selected.split(",")}:
        pytest.skip(f"MODEL_ZOO_FRAMEWORKS leaves {framework} templates to another job")


def _imputes(estimator) -> bool:
    """Does the template bring its own imputer? The engine imputes a table before an
    estimator sees it (MissingValueImputationStep), so only such a template is
    handed a missing value here."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    return isinstance(estimator, Pipeline) and any(
        isinstance(step, SimpleImputer) for _, step in estimator.steps
    )


@pytest.mark.parametrize("rel", sorted(TORCH_CASES))
def test_template_trains(rel: str) -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    torch.manual_seed(0)
    module = _load(ZOO / rel)
    model = _build(module)
    _assert_trains(torch, model, TORCH_CASES[rel](torch, module), rel)


@pytest.mark.parametrize("rel", _cases(SKLEARN_CASES))
def test_sklearn_template_fits(rel: str) -> None:
    """A fit on a tiny, linearly separable table must learn it.

    A template that fits without learning (a constant predictor, a pipeline
    step that drops every feature) predicts one class and fails the accuracy bar.
    """
    pytest.importorskip("sklearn", reason="scikit-learn not installed in this CI job")
    _skip_unless_selected("sklearn")
    import numpy as np

    module = _load(ZOO / rel)
    classes = module.output_classes
    assert module.num_feature_points > classes, f"{rel}: too few features to separate"
    rng = np.random.default_rng(0)
    y = np.arange(20 * classes) % classes
    x = rng.normal(scale=0.1, size=(len(y), module.num_feature_points))
    x[np.arange(len(y)), y] += 3.0  # class k lights up feature k

    model = _build(module)
    if _imputes(model):
        x[0, -1] = np.nan  # its own imputer must take the missing value
    model = model.fit(x, y)
    proba = model.predict_proba(x)
    assert proba.shape == (len(y), classes) and np.isfinite(proba).all(), rel
    accuracy = float((np.asarray(model.predict(x)).ravel() == y).mean())
    assert accuracy >= 0.9, f"{rel}: training accuracy {accuracy:.2f} on separable data"
    _assert_predictions_stable(model, x, lambda m, rows: m.predict_proba(rows), rel)


@pytest.mark.parametrize("rel", _cases(SKLEARN_REGRESSION_CASES))
def test_sklearn_regression_template_fits(rel: str) -> None:
    """A fit on a tiny table whose target is linear must explain it, when two features
    carry the signal and when all of them share it.

    A penalty that is too strong for unit-scale data can pass the first and drop every
    feature in the second, where each one correlates weakly. The target is z-scored, as the engine hands it to a regressor by default
    (``RegressionTargetScalingStep`` under ``normalize_regression_target``). The
    bar is a training R^2 of 0.2: a constant predictor scores 0, while a
    template's own regularisation may keep it short of 1.
    """
    pytest.importorskip("sklearn", reason="scikit-learn not installed in this CI job")
    _skip_unless_selected("sklearn")
    import numpy as np

    module = _load(ZOO / rel)
    assert module.num_feature_points >= 2, f"{rel}: too few features"
    for signal in ("two features", "every feature"):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(200, module.num_feature_points))
        line = 3.0 * x[:, 0] + 2.0 * x[:, 1] if signal == "two features" else x.sum(axis=1)
        y = 10.0 + line + rng.normal(scale=0.1, size=len(x))
        y = (y - y.mean()) / y.std()

        model = _build(module)
        if _imputes(model):
            x[0, -1] = np.nan
        model = model.fit(x, y)
        pred = np.asarray(model.predict(x), dtype=float).ravel()
        assert pred.shape == y.shape and np.isfinite(pred).all(), rel
        r2 = 1.0 - float(((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        assert r2 >= 0.2, f"{rel}: training R^2 {r2:.2f} on a target linear in {signal}"
        _assert_predictions_stable(model, x, lambda m, rows: m.predict(rows), rel)


def _planted_survival_table(features: int):
    """120 rows as (x, time, event): the higher the first feature, the sooner the event.
    A quarter of the rows are censored."""
    import numpy as np

    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, features))
    time = rng.exponential(scale=np.exp(-1.5 * x[:, 0])) + 0.01
    event = rng.random(len(x)) >= 0.25
    return x, time, event


@pytest.mark.parametrize("rel", _cases(SURVIVAL_CASES))
def test_survival_template_fits(rel: str) -> None:
    """A fit on a tiny time-to-event table with one planted risk feature must rank by it.

    Rows with a higher first feature fail sooner; a fitted model's risk scores
    must order the rows that way (Harrell's concordance of 0.7 or more, against
    0.5 for a model that learned nothing).
    """
    pytest.importorskip("sksurv", reason="scikit-survival not installed in this CI job")
    _skip_unless_selected("scikit_survival")
    import numpy as np
    from sksurv.metrics import concordance_index_censored
    from sksurv.util import Surv

    module = _load(ZOO / rel)
    x, time, event = _planted_survival_table(module.num_feature_points)
    y = Surv.from_arrays(event=event, time=time)

    model = _build(module).fit(x, y)
    risk = np.asarray(model.predict(x), dtype=float)
    assert risk.shape == (len(x),) and np.isfinite(risk).all(), rel
    cindex = concordance_index_censored(event, time, risk)[0]
    assert cindex >= 0.7, f"{rel}: concordance {cindex:.2f} on a planted risk feature"
    _assert_predictions_stable(model, x, lambda m, rows: m.predict(rows), rel)


@pytest.mark.parametrize("rel", _cases(LIFELINES_CASES))
def test_lifelines_template_fits(rel: str) -> None:
    """The planted table and the bar of ``test_survival_template_fits``, for lifelines.

    A lifelines model predicts how long a row survives, so the concordance is taken
    between the predicted and the planted times: longer predicted, later event.
    """
    pytest.importorskip("lifelines", reason="lifelines not installed in this CI job")
    _skip_unless_selected("lifelines")
    import numpy as np
    import pandas as pd
    from lifelines.utils import concordance_index

    module = _load(ZOO / rel)
    x, time, event = _planted_survival_table(module.num_feature_points)
    covariates = pd.DataFrame(x, columns=[f"x{i}" for i in range(x.shape[1])])
    frame = covariates.assign(time=time, event=event)

    model = _build(module)
    model.fit(frame, duration_col="time", event_col="event")
    survival = np.asarray(model.predict_expectation(covariates), dtype=float).ravel()
    assert survival.shape == (len(x),) and np.isfinite(survival).all(), rel
    cindex = concordance_index(time, survival, event)
    assert cindex >= 0.7, f"{rel}: concordance {cindex:.2f} on a planted risk feature"


def test_guard_rejects_a_step_that_moves_nothing() -> None:
    """The guard, shown going red: an optimizer whose step is a no-op."""
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")

    class NoStep(torch.optim.SGD):
        def step(self, closure=None):
            return None

    torch.manual_seed(0)
    rel = "tabular_classification/pytorch/fcn.py"
    module = _load(ZOO / rel)
    batch = _tabular_classification(torch, module)
    with pytest.raises(AssertionError, match="did not move"):
        _assert_trains(torch, _build(module), batch, rel, optimizer_cls=NoStep)


def test_guard_rejects_a_detached_layer_and_a_non_finite_loss() -> None:
    torch = pytest.importorskip("torch", reason="pytorch not installed in this CI job")
    torch.manual_seed(0)
    nn = torch.nn

    class Detached(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Linear(4, 4)
            self.head = nn.Linear(4, 2)

        def forward(self, x):
            return self.head(self.body(x).detach())

    batch = ((torch.randn(4, 4),), torch.tensor([0, 1, 0, 1]), nn.functional.cross_entropy)
    with pytest.raises(AssertionError, match="no gradient"):
        _assert_trains(torch, Detached(), batch, "detached")

    class Exploding(Detached):
        def forward(self, x):
            return self.head(self.body(x)) * float("nan")

    with pytest.raises(AssertionError, match="loss is nan"):
        _assert_trains(torch, Exploding(), batch, "exploding")


def test_guard_rejects_a_template_that_learns_nothing(monkeypatch) -> None:
    """The sklearn half of the guard: a constant predictor fails the accuracy bar."""
    pytest.importorskip("sklearn", reason="scikit-learn not installed in this CI job")
    from sklearn.dummy import DummyClassifier

    real_load = _load

    def constant(path):
        module = real_load(path)
        module.MyModel = lambda: DummyClassifier(strategy="most_frequent")
        module.main_method = "MyModel"
        return module

    monkeypatch.setitem(globals(), "_load", constant)
    with pytest.raises(AssertionError, match="training accuracy"):
        test_sklearn_template_fits("tabular_classification/sklearn/logistic_regression.py")


class _LeaksTheTable:
    """Scores a row against the mean of the rows it came with."""

    def predict(self, x):
        return x[:, 0] - x[:, 0].mean()


class _LosesItsState(_LeaksTheTable):
    """Scores a row alone, but leaves its coefficient out of the pickle."""

    coef = 1.0

    def __init__(self):
        self.coef = 2.0

    def predict(self, x):
        return x[:, 0] * self.coef

    def __getstate__(self):
        return {}


@pytest.mark.parametrize(
    ("model", "message"),
    [(_LeaksTheTable, "alone and"), (_LosesItsState, "pickled model predicts something else")],
)
def test_guard_rejects_an_unstable_estimator(model, message: str) -> None:
    np = pytest.importorskip("numpy", reason="numpy not installed in this CI job")
    x = np.arange(12.0).reshape(4, 3)
    with pytest.raises(AssertionError, match=message):
        _assert_predictions_stable(model(), x, lambda m, rows: m.predict(rows), "guard")


def test_guard_rejects_a_regressor_that_learns_nothing(monkeypatch) -> None:
    """The regression bar, shown going red: a mean predictor scores R^2 0."""
    pytest.importorskip("sklearn", reason="scikit-learn not installed in this CI job")
    from sklearn.dummy import DummyRegressor

    real_load = _load

    def constant(path):
        module = real_load(path)
        module.MyModel = DummyRegressor
        module.main_method = "MyModel"
        return module

    monkeypatch.setitem(globals(), "_load", constant)
    with pytest.raises(AssertionError, match="training R"):
        test_sklearn_regression_template_fits("tabular_regression/sklearn/ridge.py")


def test_guard_rejects_a_survival_model_that_ranks_nothing(monkeypatch) -> None:
    """The survival bar, shown going red: one risk score for every row."""
    pytest.importorskip("sksurv", reason="scikit-survival not installed in this CI job")
    import numpy as np

    class Constant:
        def fit(self, x, y):
            return self

        def predict(self, x):
            return np.zeros(len(x))

    real_load = _load

    def constant(path):
        module = real_load(path)
        module.MyModel = Constant
        module.main_method = "MyModel"
        return module

    monkeypatch.setitem(globals(), "_load", constant)
    with pytest.raises(AssertionError, match="concordance"):
        test_survival_template_fits("time_to_event_prediction/scikit_survival/cox_ph.py")


@pytest.mark.parametrize("rel", LIFELINES_CASES)
def test_guard_rejects_a_lifelines_model_that_ranks_nothing(rel: str, monkeypatch) -> None:
    """The lifelines bar, shown going red: one survival time for every row."""
    pytest.importorskip("lifelines", reason="lifelines not installed in this CI job")
    import numpy as np

    fitter = type(_build(_load(ZOO / rel)))

    class Constant(fitter):
        def predict_expectation(self, x):
            return np.ones(len(x))

    real_load = _load

    def constant(path):
        module = real_load(path)
        module.MyModel = Constant
        return module

    monkeypatch.setitem(globals(), "_load", constant)
    with pytest.raises(AssertionError, match="concordance 0.50"):
        test_lifelines_template_fits(rel)

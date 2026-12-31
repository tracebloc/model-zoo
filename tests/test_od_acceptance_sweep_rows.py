# mutates: tools/od_acceptance_sweep.py
"""Mutation rows for ``tools/od_acceptance_sweep.py``.

Two known-good states, each broken one change at a time, each asserting the finding by
its text. ``run_experiment`` is run on a small detector, so those rows need
PyTorch: each imports it, and fails where it is missing. ``main`` is run on the real
object detection templates with a recorded experiment for each, so no detector is built.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import shutil
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Named by its repo-relative path: the mutation-coverage gate reads the literal path.
TOOL = "tools/od_acceptance_sweep.py"


@pytest.fixture(scope="module")
def tool():
    before = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location("od_sweep_rows_tool", ROOT / TOOL)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = before
    return module


# --- one experiment on a small detector ---------------------------------------


class Experiment:
    """``run_experiment`` on a small detector whose outputs a row can change.

    ``losses`` and ``payload`` get what the detector would return, and return what it
    returns instead; ``bypass_norm`` leaves a built layer out of the forward pass.
    """

    def __init__(self, tool, monkeypatch):
        import torch

        self.tool, self.torch = tool, torch
        self.losses = self.payload = lambda value: value
        self.bypass_norm = False
        monkeypatch.setattr(tool, "build_template", lambda *args, **kwargs: (None, self.model()))

    def model(self):
        torch, experiment = self.torch, self

        class Detector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 2, 1)
                self.norm = torch.nn.GroupNorm(1, 2)
                self.head = torch.nn.Conv2d(2, 4, 1)

            def forward(self, images, targets=None):
                feature = self.conv(torch.stack(list(images)))
                if not experiment.bypass_norm:
                    feature = self.norm(feature)
                raw = self.head(feature)
                if self.training:
                    return experiment.losses({"box": raw.square().mean()})
                corner = raw.abs().mean(dim=(2, 3))[:, :2]
                return experiment.payload(
                    [
                        {
                            "boxes": torch.cat([c, c + 1]).reshape(1, 4),
                            "scores": torch.ones(1),
                            "labels": torch.ones(1, dtype=torch.int64),
                        }
                        for c in corner
                    ]
                )

        return Detector()

    def run(self, steps=3):
        return self.tool.run_experiment(
            self.torch, pathlib.Path("net.py"), steps=steps, num_classes=3, seed=0, image_size=8
        )


@pytest.fixture
def experiment(tool, monkeypatch):
    experiment = Experiment(tool, monkeypatch)
    record = experiment.run()
    assert (record["status"], record["findings"], record["divergence"]) == ("PASS", [], [])
    assert (record["steps_run"], record["n_trainable"], record["n_no_grad"]) == (3, 6, 0)
    assert record["n_preds"] == [1, 1]
    return experiment


def assert_fails(experiment, *findings):
    record = experiment.run()
    assert (record["status"], record["findings"]) == ("FAIL", list(findings))
    return record


@pytest.mark.parametrize(
    ("change", "finding"),
    [
        (lambda losses: list(losses.values()), "step 0: train mode returned list, not a dict"),
        (lambda losses: {}, "step 0: train mode returned an EMPTY loss dict"),
        (lambda losses: {"box": 1.5}, "step 0: loss 'box' is float, not a tensor"),
        (
            lambda losses: {"box": losses["box"].repeat(2)},
            "step 0: loss 'box' has shape (2,), not a scalar",
        ),
        (
            lambda losses: {"box": losses["box"] * float("nan")},
            "step 0: loss 'box' is nan, not finite",
        ),
        (
            lambda losses: {"box": losses["box"] * float("inf")},
            "step 0: loss 'box' is inf, not finite",
        ),
    ],
    ids=["list", "empty", "float", "vector", "nan", "inf"],
)
def test_row_a_loss_the_platform_cannot_sum_is_named(experiment, change, finding):
    experiment.losses = change
    record = assert_fails(experiment, finding)
    # Nothing after the bad loss was measured, and the record does not claim it was.
    assert "n_preds" not in record and "n_no_grad" not in record


def test_row_a_loss_that_breaks_after_the_last_update_is_named(experiment):
    """Steps 0 to 2 train; the fourth pass is the one that measures the gradients."""
    passes = []

    def fourth_is_nan(losses):
        passes.append(None)
        return {"box": losses["box"] * float("nan")} if len(passes) == 4 else losses

    experiment.losses = fourth_is_nan
    assert_fails(experiment, "step 3: loss 'box' is nan, not finite")


NORM_UNREACHED = (
    "2 trainable parameter(s) are not reachable from the loss through the autograd graph "
    "(a module constructed but dropped from forward() looks exactly like this): "
    "['norm.weight', 'norm.bias']"
)


def test_row_a_layer_left_out_of_the_forward_pass_is_named(experiment):
    experiment.bypass_norm = True
    assert_fails(experiment, NORM_UNREACHED)


def test_row_a_layer_used_only_in_the_early_steps_is_named(experiment):
    """Its gradient from step 2 must not stand in for the one the last pass lacks."""
    passes = []

    def left_out_after_three(losses):
        passes.append(None)
        experiment.bypass_norm = len(passes) >= 3
        return losses

    experiment.losses = left_out_after_three
    assert_fails(experiment, NORM_UNREACHED)


def test_row_a_loss_that_grows_is_divergent(experiment):
    passes = []

    def growing(losses):
        passes.append(None)
        return {"box": losses["box"] * 0 + 200.0 ** len(passes)}

    experiment.losses = growing
    record = experiment.run(steps=2)
    assert (record["status"], record["findings"]) == ("DIVERGENT", [])
    assert record["divergence"] == [
        "loss DIVERGED: 200.0 -> 40000.0, 200x its first step (> 100x). Finite, so it "
        "satisfies (internal ref)'s literal wording, and not training."
    ]


def test_row_a_single_step_is_not_a_pass(experiment):
    record = experiment.run(steps=1)
    assert (record["status"], record["findings"]) == ("DIVERGENT", [])
    assert record["divergence"] == [
        "divergence UNCHECKED: only 1 step(s) ran, so first and last loss are the same "
        "measurement -- rerun with --steps 2 or more"
    ]


def edit(**changes):
    """A payload change: each named field of the first prediction, through its function."""

    def change(predictions):
        for field, function in changes.items():
            predictions[0][field] = function(predictions[0][field])
        return predictions

    return change


NOT_XYXY = (
    "prediction 0 boxes are not xyxy (x2<x1 or y2<y1); the metrics read them as xyxy pixels"
)


def drop_labels(predictions):
    del predictions[0]["labels"]
    return predictions


@pytest.mark.parametrize(
    ("change", "finding"),
    [
        (tuple, "eval returned tuple, not a list"),
        (
            lambda predictions: predictions[:1],
            "eval returned 1 predictions for 2 images -- 1 record(s) DROPPED",
        ),
        (lambda predictions: [None, predictions[1]], "prediction 0 is NoneType, not a dict"),
        (drop_labels, "prediction 0 is missing ['labels']"),
        (
            edit(boxes=lambda boxes: boxes[:, :3]),
            "prediction 0 boxes are (1, 3), expected (N, 4)",
        ),
        (
            edit(scores=lambda scores: scores.repeat(2)),
            "prediction 0 has 1 boxes but 2 scores -- scores are not aligned with boxes",
        ),
        (
            edit(labels=lambda labels: labels[:0]),
            "prediction 0 has 1 boxes but 0 labels -- labels are not aligned with boxes",
        ),
        (edit(labels=lambda labels: labels.tolist()), "prediction 0 labels is list, not a tensor"),
        (
            edit(scores=lambda scores: scores * float("nan")),
            "prediction 0 scores hold a value that is not finite",
        ),
        (edit(boxes=lambda boxes: boxes[:, [2, 1, 0, 3]]), NOT_XYXY),
        (edit(boxes=lambda boxes: boxes[:, [0, 3, 2, 1]]), NOT_XYXY),
    ],
    ids=["tuple", "dropped", "none", "no-labels", "width", "scores", "labels", "list",
         "nan-score", "x2-below-x1", "y2-below-y1"],
)
def test_row_a_prediction_the_metrics_cannot_read_is_named(experiment, change, finding):
    experiment.payload = change
    assert_fails(experiment, finding)


def test_row_an_exception_is_the_templates_failure(experiment):
    def broken(predictions):
        raise RuntimeError("no kernel")

    experiment.payload = broken
    assert_fails(experiment, "RuntimeError: no kernel")


# --- the whole sweep on recorded experiments ----------------------------------

RECORD = {
    "status": "PASS",
    "findings": [],
    "divergence": [],
    "steps_run": 2,
    "loss_first": 2.0,
    "loss_last": 1.0,
    "loss_decreased": True,
    "n_preds": [1, 0],
    "n_zero_grad": 0,
    "observed_input_shape": [2, 3, 800, 800],
}
FCOS = "object_detection/pytorch/fcos.py"


class Sweep:
    """``main`` on a copy of the real templates; ``records`` overrides one by (key, seed)."""

    def __init__(self, tool, root, monkeypatch, capsys):
        self.tool, self.root, self.capsys, self.records = tool, root, capsys, {}
        self.contracts = root / "contracts"
        shutil.copytree(tool.OD_ROOT, root / "model_zoo/object_detection")
        shutil.copytree(tool.CONTRACTS_DIR, self.contracts)
        monkeypatch.setattr(tool, "REPO_ROOT", root)
        monkeypatch.setattr(tool, "OD_ROOT", root / "model_zoo/object_detection")
        monkeypatch.setitem(tool.od_templates.__globals__, "OD_ROOT", tool.OD_ROOT)
        monkeypatch.setattr(tool, "CONTRACTS_DIR", self.contracts)
        monkeypatch.setattr(tool, "run_experiment", self.recorded)

    def recorded(self, torch, path, *, seed, **_):
        return {**RECORD, **self.records.get((self.tool.template_key(path), seed), {})}

    def rewrite(self, path, old, new):
        text = path.read_text(encoding="utf-8")
        assert text.count(old) == 1
        path.write_text(text.replace(old, new), encoding="utf-8")
        assert new in path.read_text(encoding="utf-8")

    def run(self, *args):
        """The exit status, the rows by template, and what went to stderr."""
        out = self.root / "report.json"
        self.capsys.readouterr()
        status = self.tool.main(["--steps", "2", "--out", str(out), *map(str, args)])
        report = json.loads(out.read_text(encoding="utf-8"))
        rows = {row["template"]: row for row in report["templates"]}
        return status, rows, self.capsys.readouterr().err


@pytest.fixture
def sweep(tool, tmp_path, monkeypatch, capsys):
    import torch  # noqa: F401 -- `sweep` imports it, to hand it to `run_experiment`

    sweep = Sweep(tool, tmp_path, monkeypatch, capsys)
    status, rows, err = sweep.run()
    assert (status, err) == (0, "")
    assert {"fcos", "faster_rcnn_resnet"} <= rows.keys()
    assert {row["status"] for row in rows.values()} == {"PASS"}
    return sweep


DIVERGED = {
    "status": "DIVERGENT",
    "divergence": ["loss DIVERGED"],
    "loss_last": 900.0,
    "loss_decreased": False,
}


def test_row_one_divergent_run_of_two_is_the_templates_status(sweep):
    sweep.records["fcos", 1] = DIVERGED
    status, rows, err = sweep.run()
    assert (status, err) == (1, "\nDIVERGENT (finite, not training): ['fcos']\n")
    fcos = rows["fcos"]
    assert (fcos["status"], fcos["flaky"], fcos["divergence"]) == (
        "DIVERGENT", True, ["loss DIVERGED"]
    )
    # The numbers beside the status are the divergent run's, not the first run's.
    assert (fcos["loss_last"], fcos["loss_decreased"]) == (900.0, False)
    assert {row["status"] for key, row in rows.items() if key != "fcos"} == {"PASS"}


def test_row_a_failed_run_outranks_a_divergent_one(sweep):
    sweep.records["fcos", 0] = {"status": "FAIL", "findings": ["OSError: gone"], "n_preds": None}
    sweep.records["fcos", 1] = DIVERGED
    status, rows, err = sweep.run()
    assert (status, err) == (1, "\nFAIL: ['fcos']\n")
    assert (rows["fcos"]["status"], rows["fcos"]["findings"]) == ("FAIL", ["OSError: gone"])
    assert rows["fcos"]["quality_cause"] == "inference-not-reached"


def test_row_a_template_with_no_image_size_fails_without_a_run(sweep):
    path = sweep.root / "model_zoo" / FCOS
    size = re.search(r"^image_size = \d+\n", path.read_text(encoding="utf-8"), re.MULTILINE)[0]
    sweep.rewrite(path, size, "image_size = int('800')\n")
    status, rows, err = sweep.run()
    assert (status, err) == (1, "\nFAIL: ['fcos']\n")
    assert rows["fcos"]["findings"] == [
        "no module-level `image_size` declaration to size the batch"
    ]


def test_row_a_dropped_alias_takes_its_template_out_of_the_sweep(sweep):
    """``rcnn`` is how ``faster_rcnn_resnet.py`` declares the family."""
    (schema,) = sweep.contracts.glob("object_detection_families.v*.json")
    document = json.loads(schema.read_text(encoding="utf-8"))
    family = next(f for f in document["families"] if f["family"] == sweep.tool.FAMILY)
    assert family["aliases"] == ["rcnn"]
    family["aliases"] = []
    schema.write_text(json.dumps(document), encoding="utf-8")
    _, rows, _ = sweep.run()
    assert "fcos" in rows and "faster_rcnn_resnet" not in rows
    uncovered = json.loads((sweep.root / "report.json").read_text())["roster"]["uncovered"]
    assert "pytorch/faster_rcnn_resnet.py" in {entry["template"] for entry in uncovered}


def refuses(sweep, *args):
    with pytest.raises(SystemExit) as refusal:
        sweep.run(*args)
    return str(refusal.value)


def test_row_a_schema_without_the_family_is_refused(sweep):
    (schema,) = sweep.contracts.glob("object_detection_families.v*.json")
    document = json.loads(schema.read_text(encoding="utf-8"))
    kept = [f for f in document["families"] if f["family"] != sweep.tool.FAMILY]
    assert len(kept) == len(document["families"]) - 1
    schema.write_text(json.dumps({**document, "families": kept}), encoding="utf-8")
    assert refuses(sweep) == f"{schema.name}: no 'torchvision_detection' family entry"


def test_row_an_empty_roster_is_refused(sweep):
    for path in sweep.tool.family_templates():
        path.unlink()
    assert sweep.tool.od_templates() and not sweep.tool.family_templates()
    assert refuses(sweep).startswith("the 'torchvision_detection' roster is empty")


def test_row_a_misspelt_only_name_is_refused(sweep):
    assert sweep.run("--only", "fcos")[1].keys() == {"fcos"}
    refusal = refuses(sweep, "--only", "fcos", "--only", "fcos_resnet")
    assert refusal.splitlines()[0] == (
        "--only names no template in the 'torchvision_detection' roster: fcos_resnet"
    )


def test_row_a_selection_that_skips_everything_is_refused(sweep):
    slow = "fcos_convnext_small"
    assert sweep.run("--only", slow)[1].keys() == {slow}
    refusal = refuses(sweep, "--only", slow, "--skip-slow")
    assert refusal.startswith("the selection is empty, so this sweep would assert nothing.")


def test_row_a_report_with_no_template_is_not_a_pass(tool):
    assert tool.exit_code({"templates": [{"status": "PASS"}]}) == 0
    assert tool.exit_code({"templates": []}) == 1


# --- the optimizer the platform builds ----------------------------------------

ADAPTER = '''\
optimizers = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam}
initial_learning_rate = 0.001
return optimizer_class(model.parameters(), lr=learning_rate)
'''


@pytest.fixture
def engine(sweep):
    """A checkout holding the lines the sweep's constants are a copy of."""
    adapter = sweep.root / "engine" / sweep.tool.ENGINE_ADAPTER_PATH
    adapter.parent.mkdir(parents=True)
    adapter.write_text(ADAPTER)
    assert sweep.run("--engine", sweep.root / "engine")[0] == 0
    return adapter


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("lr=learning_rate)", "lr=learning_rate, momentum=0.9)",
         "`_construct_optimizer`'s CPU return no longer reads"),
        ("= 0.001", "= 0.01", "default lr is 0.01, this sweep uses 0.001"),
        ("initial_learning_rate", "learning_rate_0",
         "no `initial_learning_rate = <float>` found"),
        ('"sgd": torch.optim.SGD', '"sgd": torch.optim.Adam',
         "the optimizer table no longer maps 'sgd' to torch.optim.SGD"),
    ],
    ids=["momentum", "rate", "no-rate", "optimizer"],
)
def test_row_an_engine_that_builds_another_optimizer_is_refused(sweep, engine, old, new, problem):
    sweep.rewrite(engine, old, new)
    lines = refuses(sweep, "--engine", sweep.root / "engine").splitlines()
    assert lines[0] == "engine hyperparameter contract disagrees with this sweep's constants:"
    assert len(lines) == 2
    assert lines[1].startswith(f"  {sweep.tool.ENGINE_ADAPTER_PATH}: {problem}")


def test_row_a_path_that_is_no_engine_checkout_is_refused(sweep, engine):
    engine.unlink()
    assert not engine.exists()
    refusal = refuses(sweep, "--engine", sweep.root / "engine")
    assert f"{engine} does not exist" in refusal

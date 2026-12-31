# mutates: tools/prep_offline_weights.py
"""Mutation rows for ``tools/prep_offline_weights.py``.

The tool writes a weight file only once the shipped template has built with no network
and loaded it. These rows need PyTorch and fail where it is missing. Each starts from two
small templates for which the tool writes the file, changes one of them, and asserts that
nothing is written and why.
"""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Named by its repo-relative path: the mutation-coverage gate reads the literal path.
TOOL = "tools/prep_offline_weights.py"

TEMPLATE = '''\
import os
import socket

from torch import nn

main_class = "MyModel"


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Linear(4, 4)
'''


class Prep:
    """The original template, the shipped one, and the tool run on both."""

    def __init__(self, root, monkeypatch, capfd):
        self.monkeypatch, self.capfd = monkeypatch, capfd
        self.prep, self.ship, self.out = (root / n for n in ("prep.py", "ship.py", "out.pkl"))
        self.prep.write_text(TEMPLATE)
        self.ship.write_text(TEMPLATE)
        spec = importlib.util.spec_from_file_location("prep_offline_rows_tool", ROOT / TOOL)
        self.tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.tool)

    def rewrite(self, path, old, new):
        assert TEMPLATE.count(old) == 1
        path.write_text(TEMPLATE.replace(old, new))
        assert path.read_text() != TEMPLATE

    def run(self):
        paths = ["--prep", self.prep, "--ship", self.ship, "--out", self.out]
        self.monkeypatch.setattr(sys, "argv", [TOOL, *map(str, paths)])
        self.out.unlink(missing_ok=True)
        return self.tool.main()

    def refusal(self):
        """What the check of the shipped template said when it refused it."""
        self.capfd.readouterr()
        with pytest.raises(subprocess.CalledProcessError):
            self.run()
        assert not self.out.exists()
        return self.capfd.readouterr().err


@pytest.fixture
def prep(tmp_path, monkeypatch, capfd):
    import torch

    prep = Prep(tmp_path, monkeypatch, capfd)
    assert prep.run() == 0
    assert set(torch.load(prep.out, weights_only=True)) == {"body.weight", "body.bias"}
    return prep


BUILD = "        super().__init__()\n"


@pytest.mark.parametrize(
    "call",
    [
        "socket.create_connection(('127.0.0.1', 9))",
        "socket.getaddrinfo('localhost', 9)",
        "socket.socket().connect(('127.0.0.1', 9))",
        "socket.socket().connect_ex(('127.0.0.1', 9))",
    ],
)
def test_row_a_shipped_template_that_opens_a_connection_is_refused(prep, call):
    prep.rewrite(prep.ship, BUILD, f"{BUILD}        {call}\n")
    assert "offline verification: network access blocked" in prep.refusal()


@pytest.mark.parametrize(
    "variable",
    ["HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "TORCH_HOME"],
)
def test_row_a_shipped_template_that_reads_a_warm_cache_is_refused(
    prep, tmp_path, monkeypatch, variable
):
    """The template builds from a file in the user's own cache, which no customer has."""
    cache = tmp_path / "warm"
    cache.mkdir()
    (cache / "config.json").write_text("{}")
    monkeypatch.setenv(variable, str(cache))
    read = f"open(os.path.join(os.environ['{variable}'], 'config.json')).close()"
    prep.rewrite(prep.prep, BUILD, f"{BUILD}        {read}\n")
    assert prep.run() == 0
    prep.rewrite(prep.ship, BUILD, f"{BUILD}        {read}\n")
    assert "FileNotFoundError" in prep.refusal()


@pytest.mark.parametrize("variable", ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"])
def test_row_a_shipped_template_that_builds_only_online_is_refused(prep, monkeypatch, variable):
    monkeypatch.delenv(variable, raising=False)
    online = f"assert os.environ.get('{variable}') != '1', 'offline'"
    prep.rewrite(prep.prep, BUILD, f"{BUILD}        {online}\n")
    assert prep.run() == 0
    prep.rewrite(prep.ship, BUILD, f"{BUILD}        {online}\n")
    assert "AssertionError: offline" in prep.refusal()


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("self.body =", "self.trunk =", 'Unexpected key(s) in state_dict: "body.weight"'),
        ("nn.Linear(4, 4)", "nn.Linear(4, 5)", "size mismatch for body.weight"),
    ],
    ids=["renamed-layer", "resized-layer"],
)
def test_row_a_shipped_template_the_weights_do_not_fit_is_refused(prep, old, new, reason):
    prep.rewrite(prep.ship, old, new)
    assert reason in prep.refusal()


def test_row_a_shipped_template_without_an_entry_point_is_refused(prep):
    prep.rewrite(prep.ship, 'main_class = "MyModel"\n', 'main_class = "Model"\n')
    assert "no main_class/main_method entry point found" in prep.refusal()

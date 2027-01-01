# Makefile for tracebloc/model-zoo — uniform entry points.
#
# Every active tracebloc repo exposes the SAME entry points, so "run
# your tests before you push" stops being a rule you can only obey with
# per-repo tribal knowledge:
#
#   make pre-push   lint only: what the git pre-push hook runs. Budget: seconds.
#   make check      lint + `pytest tests/` in the active environment. Minutes with torch.
#   make check-all  everything CI runs (bar the CI-only heavy suites).
#   make setup      install what those targets need, and a git pre-push hook
#                   that runs `make pre-push` (skip once with --no-verify).
#
# CI first: the laptop keeps only the fast kinds (the toolchain preflight and
# ruff); the test suite runs on GitHub, in tests.yml's pytest jobs.
#
# This file is a THIN WRAPPER over ci.yml and tests.yml. It introduces no
# new tool, no new config and no new rule. When either changes, change the
# matching line here.
#
# Uses whatever python/pytest is on PATH, i.e. your active virtualenv.

.DEFAULT_GOAL := help

PYTHON ?= python3
PYTEST ?= $(PYTHON) -m pytest

# Lint tools are invoked through $(PYTHON) -m, not as bare commands on
# PATH. `setup` pip-installs them into $(PYTHON)'s environment at a
# pinned version; a bare `ruff` would resolve to whatever happens to be
# first on PATH — a homebrew build, another venv — and the pin the
# comment promises would silently not be the thing that ran. (Bugbot,
# (internal ref).)

# tests.yml fans the same `pytest tests/` out across three framework
# environments. Locally you install one; FRAMEWORK picks which
# .github/requirements/<name>.txt `make setup` installs.
FRAMEWORK ?= pytorch

# The venv `mutation-nightly` runs in. Its own, because the weekly runner's
# python3 is externally managed (PEP 668); point it at an existing one to reuse it.
MUTATION_VENV ?= .venv-mutation

.PHONY: help
help:
	@echo "tracebloc/model-zoo — make targets"
	@echo
	@echo "  pre-push    ruff — what the pre-push hook runs; the tests run in CI"
	@echo "  check       ruff + all of pytest tests/, in the active environment"
	@echo "  check-all   the same, verbose — CI's extra width is three framework envs"
	@echo "  setup       pip install the lint + FRAMEWORK requirement sets; installs the pre-push hook"
	@echo "  install-hooks  (re)install the git pre-push hook that runs 'make pre-push'"
	@echo
	@echo "  individual: lint test index"
	@echo "  reference   store what the templates compute now, after a deliberate change"
	@echo "              (ONLY=<name> for some of them); needs the pytorch requirements"
	@echo
	@echo "  mutation-nightly  every mutation row, in its own venv (MUTATION_VENV);"
	@echo "                    the weekly run. pytest tests/ and check deselect them."
	@echo
	@echo "  CI runs 'pytest tests/' three times, once per framework env:"
	@echo "  pytorch, sklearn, survival. Locally you have one."
	@echo "  Pick it with:  make setup FRAMEWORK=sklearn"

# ---- pre-push: the laptop tier --------------------------------------
#
# The pre-push hook runs `make pre-push` when this target exists, else
# `make check`. It names only fast kinds, and each also runs in a CI job on
# every pull request:
#   lint    ci.yml's `ruff` job runs `make lint`.
# The hook runs guard-toolchain itself, before this target, and lets the push
# through when the toolchain is missing; so it is not named here. The tests
# (`make test`) run only on GitHub: tests.yml's pytest jobs, once per framework env.
.PHONY: pre-push
pre-push: lint
	@echo "==> pre-push: green (the tests run in CI)"

# ---- check: lint + tests -----------------------------------------
#
# `check` and `check-all` differ only in verbosity: both run `pytest tests/`.
# CI adds breadth, the same tests in three framework environments, which one
# environment cannot reproduce.
# guard-toolchain: can this shell actually run `make check`? A GUI/IDE git client
# (VS Code, Tower, GitKraken) launches the pre-push hook on a thin PATH that has
# system `make` and often a bare `python3`, but NOT the virtualenv these checks
# were installed into — so `make check` hard-fails on "No module named ruff" with
# no --no-verify to escape (the make-vs-toolchain shape of
# (internal ref)). `check` depends on this and the hook runs it first, so a push
# from such a client degrades to a skip instead of a hard block.
#
# It asks the TOOLS, not the DEPENDENCIES: whether $(PYTHON) can run the linters
# and test runner check invokes, not whether every package is installed. A
# genuinely broken venv still fails `make check` when run from a real shell.
.PHONY: guard-toolchain
guard-toolchain:
	@command -v "$(PYTHON)" >/dev/null 2>&1 || { \
	  echo "not on PATH: $(PYTHON) — activate your virtualenv, then run: make setup"; \
	  exit 1; }
	@missing=''; \
	for m in ruff pytest; do \
	  "$(PYTHON)" -m "$$m" --version >/dev/null 2>&1 || missing="$$missing $$m"; \
	done; \
	[ -z "$$missing" ] || { \
	  echo "$(PYTHON) cannot run:$$missing — activate your virtualenv, then run: make setup"; \
	  exit 1; }

.PHONY: check
check: guard-toolchain lint test
	@echo "==> check: green (CI additionally runs these under 3 framework envs)"

.PHONY: check-all
check-all: lint
	$(PYTEST) tests/ -v
	@echo "==> check-all: green (CI additionally runs these under 3 framework envs)"

# setup: install dependencies, then install the git pre-push hook — the
# later step of (internal ref) — via the install-hooks target below.
.PHONY: setup
setup:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r .github/requirements/lint.txt
	$(PYTHON) -m pip install -r .github/requirements/test.txt -r .github/requirements/$(FRAMEWORK).txt
	@echo "==> setup: lint + $(FRAMEWORK) requirements installed; run 'make check'"
	@$(MAKE) --no-print-directory install-hooks

# test-hooks: run the behaviour tests of this Makefile's own targets on demand; needs
# the ruff `make setup` installs. The pre-push installer and its hook are the generated
# snippet's, tested where it lives.
# Not a `check` dependency: it runs real `make` in throwaway repos, so an
# environment quirk (old git, noexec /tmp) could block a local push. CI runs it
# in the ruff job. Run it directly with `make test-hooks`.
.PHONY: test-hooks
test-hooks:
	@sh scripts/tests/test-pre-push-hook.sh

# The one pre-push installer, generated: `make install-hooks` writes the hook that runs
# `make pre-push` (or `make check` where there is none), `make hooks-status` says whether
# it is current. Never edit .github/install-hooks.mk here; it is rendered from the org's
# canonical copy.
include .github/install-hooks.mk

# ---- individual targets ------------------------------------------

# lint: ci.yml's `ruff` job, same selection and same path. Deliberately
# narrower than the org default: this tree is example model code, and
# the three families here are the ones that mean "this file is broken".
.PHONY: lint
lint:
	$(PYTHON) -m ruff check --select=F401,F821,E9 model_zoo/

# test: tests.yml's `pytest tests/` (one framework env at a time locally). Like
# tests.yml, it deselects the mutation rows: `mutation-nightly` runs them.
.PHONY: test
test:
	$(PYTEST) tests/ -q

# mutation-nightly: every mutation row and nothing else, and non-zero on any
# failure: the entry .github/workflows/mutation-nightly.yml runs weekly. The rows
# files come from .github/mutation-coverage.yml through tests/mutation_selection.py,
# which also picks the rows inside them. The venv gets the pinned PyTorch set: some rows
# build small models, and fail without it.
.PHONY: mutation-nightly
mutation-nightly:
	[ -x "$(MUTATION_VENV)/bin/python" ] || $(PYTHON) -m venv "$(MUTATION_VENV)"
	"$(MUTATION_VENV)/bin/python" -m pip install --quiet --disable-pip-version-check \
	  -r .github/requirements/test.txt -r .github/requirements/pytorch.txt
	files="$$($(PYTHON) tests/mutation_selection.py)" && \
	  "$(MUTATION_VENV)/bin/python" -m pytest --mutation-rows -v $$files

# index: rebuild model_zoo/index.v1.json after changing a template's
# batch_size, architecture or estimator. tests/test_zoo_index.py fails until the
# rebuilt file is committed. Rows whose framework is not installed here are
# carried from the committed file; CI recomputes them.
.PHONY: index
index:
	$(PYTHON) tools/build_index.py

# reference: rewrite tests/template_reference.json, the output each template gives to a
# fixed input with fixed weights. For a deliberate change to a template's calculation:
# weights hosted or trained before it now give other predictions, so read the diff.
# ONLY=<name> rewrites the templates whose name matches. Needs PyTorch.
ONLY ?=
.PHONY: reference
reference:
	$(PYTHON) -c "import torch"
	MODEL_ZOO_REFERENCE=write $(PYTEST) tests/test_template_reference.py -q $(if $(ONLY),-k "$(ONLY)")

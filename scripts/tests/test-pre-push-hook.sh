#!/bin/sh
# test-pre-push-hook.sh — behaviour tests for this repo's own Makefile targets,
# driven by running real `make` against a copy of the Makefile in a throwaway git
# repo. Pure POSIX sh, no bats/pytest dependency, so `make test-hooks` runs it
# anywhere.
#
# Covers: `make lint` fails on each kind of broken file it selects; pre-push, check,
# check-all, test and mutation-nightly run their steps and fail when a step fails;
# guard-toolchain fails on a tool it cannot run and passes when it can.
# `make lint` runs the real ruff of $PYTHON; every other target gets a stub.
# The pre-push installer and the hook it writes are the generated
# .github/install-hooks.mk, byte for byte the org's canonical copy, and are tested
# where that copy lives.
set -eu

# Hermetic: ignore the developer's global/system git config; every git here sees
# only local config.
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null

# `make test-hooks` exports its own flags and variables (`-i` and `-n` would change every
# result below). PYTHON stays: it names the interpreter that has ruff.
unset MAKEFLAGS MFLAGS MAKELEVEL PYTEST MUTATION_VENV
PYTHON="${PYTHON:-python3}"

REPO_ROOT=$(unset CDPATH; cd -- "$(dirname -- "$0")/../.." && pwd)
# interpreter <PYTHON>: a relative path (`.venv/bin/python`) is one under the repo, and
# this script leaves the repo; a bare name is found on PATH.
interpreter() { case "$1" in /*) echo "$1" ;; */*) echo "$REPO_ROOT/$1" ;; *) echo "$1" ;; esac; }
PYTHON=$(interpreter "$PYTHON")
MAKEFILE="$REPO_ROOT/Makefile"
fails=0
check() { if [ "$1" = "$2" ]; then echo "  ok: $3"; else echo "  FAIL: $3 (got '$1', want '$2')"; fails=$((fails + 1)); fi; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
git init -q .
git config user.email t@t; git config user.name t
cp "$MAKEFILE" ./Makefile
# The Makefile includes the generated installer, so the copy needs it beside it.
mkdir -p .github && cp "$REPO_ROOT/.github/install-hooks.mk" .github/

# target <make arguments>: `ok` when make succeeds, else `fails`.
target() { if make -s "$@" >out 2>&1; then echo ok; else echo fails; fi; }

check "$(interpreter .venv/bin/python)" "$REPO_ROOT/.venv/bin/python" "a relative PYTHON is under the repo"
check "$(interpreter /usr/bin/python3)" "/usr/bin/python3" "an absolute PYTHON is kept"
check "$(interpreter python3)" "python3" "a bare PYTHON is found on PATH"

# --- lint, with the real ruff ---
mkdir -p model_zoo
printf 'x = 1\n' > model_zoo/template.py
if ! "$PYTHON" -m ruff --version >/dev/null 2>&1; then
  check "missing" "installed" "ruff in $PYTHON's environment (pip install -r .github/requirements/lint.txt)"
fi
check "$(target lint PYTHON="$PYTHON")" "ok" "lint passes a clean file"
# broken <rule> <file text>: lint fails on the file, for that rule.
broken() {
  printf "$2" > model_zoo/template.py
  check "$(target lint PYTHON="$PYTHON")" "fails" "lint fails on $1"
  check "$(grep -c "$1" out || true)" "1" "lint reports $1"
}
broken F821 'x = undefined_name\n'
broken F401 'import os\n'
broken E902 '\377\n'
rm model_zoo/template.py

# --- the other targets, with a stub interpreter ---
# It logs each call, prints a rows file for mutation_selection.py, and fails the one
# call that contains $STUB_FAILS.
stub="$work/stub-python"
cat > "$stub" <<'STUB'
#!/bin/sh
echo "$*" >> "$STUB_LOG"
if [ -n "${STUB_FAILS:-}" ]; then
  case "$*" in *"$STUB_FAILS"*) exit 1 ;; esac
fi
case "$*" in *mutation_selection.py*) echo tests/test_stub_rows.py ;; esac
STUB
chmod +x "$stub"
mkdir -p venv/bin && cp "$stub" venv/bin/python
export STUB_LOG="$work/calls"

# stubbed <call to fail, or empty> <target>: the target's result; its calls land in ./calls.
stubbed() {
  : > "$STUB_LOG"
  STUB_FAILS="$1" target "$2" PYTHON="$stub" MUTATION_VENV=venv
}
# calls <text>: how many logged calls contain it.
calls() { grep -c -F -e "$1" "$STUB_LOG" || true; }

LINT="-m ruff check"
TESTS="-m pytest tests/"
ROWS="-m pytest --mutation-rows"

# steps <target> <call>...: the target passes, makes each call once, and fails when one fails.
steps() {
  t="$1"; shift
  check "$(stubbed "" "$t")" "ok" "$t passes when every step passes"
  for call in "$@"; do check "$(calls "$call")" "1" "$t runs '$call'"; done
  for call in "$@"; do check "$(stubbed "$call" "$t")" "fails" "$t fails when '$call' fails"; done
}
steps lint "$LINT"
steps test "$TESTS"
steps pre-push "$LINT"
steps guard-toolchain "-m ruff --version" "-m pytest --version"
steps check "-m ruff --version" "-m pytest --version" "$LINT" "$TESTS"
steps check-all "$LINT" "$TESTS"
steps mutation-nightly "-m pip install" "tests/mutation_selection.py" "$ROWS"

# The weekly run gets the files the selection prints, and does not run without them.
stubbed "" mutation-nightly >/dev/null
check "$(calls "$ROWS -v tests/test_stub_rows.py")" "1" "mutation-nightly passes the rows files to pytest"
stubbed "tests/mutation_selection.py" mutation-nightly >/dev/null
check "$(calls "$ROWS")" "0" "mutation-nightly runs no rows when its file list fails"

# guard-toolchain names the tool it could not run.
for tool in ruff pytest; do
  stubbed "-m $tool --version" guard-toolchain >/dev/null
  check "$(grep -c "cannot run: $tool " out || true)" "1" "guard-toolchain names $tool"
done

echo "--- Makefile behaviour tests: $( [ "$fails" -eq 0 ] && echo ALL GREEN || echo "$fails FAILED" ) ---"
[ "$fails" -eq 0 ]

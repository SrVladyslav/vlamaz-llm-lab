#!/bin/sh
# ^ "Shebang": tells the OS to run this file with sh (the POSIX shell).

# Usage: ./scripts/test.sh [pytest options]
#   e.g. ./scripts/test.sh -k load
# Runs the tests.

# Stop the whole script as soon as any command fails (exits non-zero).
set -e

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------
# ANSI escape codes: 32 = green, 31 = red, 1 = bold, 0 = reset.
# [ -t 1 ] is true when stdout is a terminal. When output is redirected to a
# file, we skip colors so the file stays clean.
if [ -t 1 ]; then
    GREEN=$(printf '\033[32m')
    RED=$(printf '\033[31m')
    BOLD=$(printf '\033[1m')
    RESET=$(printf '\033[0m')
else
    GREEN=; RED=; BOLD=; RESET=
fi

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
# ok "text"   -> prints a green check mark followed by the text.
ok() { printf '%s✔%s %s\n' "$GREEN" "$RESET" "$1"; }

# fail "text" -> prints a red cross followed by the text, to stderr.
fail() { printf '%s✘%s %s\n' "$RED" "$RESET" "$1" >&2; }

# ---------------------------------------------------------------------------
# Do the work
# ---------------------------------------------------------------------------
# Move to the project root (the parent of this script's folder), so the
# script works no matter which folder you run it from.
cd "$(dirname "$0")/.."

printf '%sRunning tests%s\n' "$BOLD" "$RESET"

# No spinner here: we want to see pytest's output while it runs.
# "$@" passes any extra arguments of this script on to pytest.
if uv run pytest -v "$@"; then
    printf '\n'
    ok "Tests passed"
else
    printf '\n'
    fail "Tests failed"
    exit 1
fi

#!/bin/sh
# ^ "Shebang": tells the OS to run this file with sh (the POSIX shell).

# Usage: ./scripts/push.sh "commit message"
# Stages, commits and pushes everything.

# Stop the whole script as soon as any command fails (exits non-zero).
set -e

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------
# Terminals understand "ANSI escape codes": \033[ starts one, the number picks
# the style, and m ends it. 32 = green, 31 = red, 33 = yellow, 1 = bold,
# 0 = reset back to normal. Without the reset, everything after stays colored.
#
# [ -t 1 ] is true when output (file descriptor 1 = stdout) is a terminal.
# When output is redirected to a file, we skip colors so the file stays clean.
if [ -t 1 ]; then
    # $(printf '...') turns the \033 text into the real escape character.
    GREEN=$(printf '\033[32m')
    RED=$(printf '\033[31m')
    YELLOW=$(printf '\033[33m')
    BOLD=$(printf '\033[1m')
    RESET=$(printf '\033[0m')
else
    # Not a terminal: every color is an empty string, so nothing is printed.
    GREEN=; RED=; YELLOW=; BOLD=; RESET=
fi

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
# ok "text"   -> prints a green check mark followed by the text.
# printf replaces each %s with the next argument, in order.
ok() { printf '%s✔%s %s\n' "$GREEN" "$RESET" "$1"; }

# fail "text" -> prints a red cross followed by the text.
# >&2 sends it to stderr (the error stream) instead of normal output.
fail() { printf '%s✘%s %s\n' "$RED" "$RESET" "$1" >&2; }

# run "label" command arg1 arg2 ...
# Runs the command while showing a spinner next to the label.
# On success prints ✔ label. On failure prints ✘ label, then the
# command's output so you can see the error, and stops the script.
run() {
    label=$1        # The first argument is the text to show.
    shift           # Drop it: now "$@" holds only the command and its args.

    log=$(mktemp)   # Create a temporary file to hold the command's output.

    # Run the command in the background (&), sending its normal output (>)
    # and its errors (2>&1) to the temp file, so they don't mess up the spinner.
    "$@" >"$log" 2>&1 &
    pid=$!          # $! is the process id of that background command.

    i=0             # Counts the spinner frames.
    # kill -0 doesn't kill anything: it only checks that the process still
    # exists. So this loop keeps going while the command is running.
    while kill -0 "$pid" 2>/dev/null; do
        # Pick one character of '|/-\' based on i: 1st, 2nd, 3rd, 4th, 1st...
        # (i % 4 is the remainder of i / 4, i.e. 0, 1, 2, 3, 0, ...)
        frame=$(printf '%s' '|/-\' | cut -c$((i % 4 + 1)))
        # \r moves the cursor back to the start of the line, so each frame
        # draws over the previous one instead of printing a new line.
        printf '\r%s%s%s %s' "$YELLOW" "$frame" "$RESET" "$label"
        i=$((i + 1))
        sleep 0.1   # Wait 0.1 seconds between frames.
    done

    # \r back to the start of the line, \033[K erases the rest of it,
    # so the spinner disappears before we print the final ✔ or ✘ line.
    printf '\r\033[K'

    # wait returns the exit code of the background command:
    # 0 (success) runs the "then" branch, anything else runs "else".
    # Inside an if, a failure does not trigger set -e.
    if wait "$pid"; then
        ok "$label"
    else
        fail "$label"
        cat "$log" >&2  # Show what the command printed, to explain the error.
        rm -f "$log"    # Delete the temp file.
        exit 1          # Stop the script: don't push after a failure.
    fi
    rm -f "$log"        # Success: delete the temp file too.
}

# ---------------------------------------------------------------------------
# Check the commit message
# ---------------------------------------------------------------------------
# "$1" is the first argument passed to the script (the commit message).
# tr -d '[:space:]' deletes all spaces/tabs/newlines from it; if nothing is
# left (-z = "is empty"), the message was missing, "" or only spaces.
if [ -z "$(printf '%s' "$1" | tr -d '[:space:]')" ]; then
    fail "The commit message must not be empty."
    # $0 is the name the script was called with, e.g. ./scripts/push.sh
    printf 'Usage: %s "commit message"\n' "$0" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Do the work
# ---------------------------------------------------------------------------
# Move to the project root (the parent of this script's folder), so that
# "git add ." covers the whole project wherever you run the script from.
cd "$(dirname "$0")/.."

run "Staging changes"     git add .             # Stage every change.
run "Committing: $1"      git commit -m "$1"    # Commit with your message.
run "Pushing to remote"   git push              # Upload to GitHub.

# \n prints an empty line first, then a bold green success message.
printf '\n%s%s🚀 Done!%s\n' "$BOLD" "$GREEN" "$RESET"

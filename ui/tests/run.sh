#!/usr/bin/env bash
# Build and run the host test of ../story.c. Needs only a C compiler.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

out=$(mktemp)
trap 'rm -f "$out"' EXIT
${CC:-cc} -std=c11 -Wall -Wextra -g -fsanitize=address,undefined -o "$out" story_test.c ../story.c
"$out"

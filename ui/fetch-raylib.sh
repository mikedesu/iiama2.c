#!/usr/bin/env bash
# Fetch the raylib sources the UI builds against into vendor/raylib.
# They are not committed here: run this once after cloning.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

TAG=6.0
COMMIT=dbc56a87da87d973a9c5baa4e7438a9d20121d28 # what the tag pointed at on 2026-11-29

rm -rf vendor/raylib.tmp
mkdir -p vendor
git -c advice.detachedHead=false clone --quiet --depth 1 --filter=blob:none --sparse --branch "$TAG" \
    https://github.com/raysan5/raylib vendor/raylib.tmp
if [[ $(git -C vendor/raylib.tmp rev-parse HEAD) != "$COMMIT" ]]; then
    echo "fetch-raylib: tag $TAG no longer points at $COMMIT" >&2
    exit 1
fi
git -C vendor/raylib.tmp sparse-checkout set src
rm -rf vendor/raylib.tmp/.git vendor/raylib
mv vendor/raylib.tmp vendor/raylib
echo "raylib $TAG is in $PWD/vendor/raylib"

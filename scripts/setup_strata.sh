#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Strata release 0.2.30, Control / Qwen4 engine 0.1.79.
export STRATA_FEED=https://github.com/Niko1221/Strata/releases/download/v0.2.30
export STRATA_UPDATE_FEED="$STRATA_FEED/strata-feed.json"
export STRATA_DATA_DIR="$PWD/data/strata-0.2.30"
export STRATA_BIN_DIR="$STRATA_DATA_DIR/bin"
mkdir -p "$STRATA_DATA_DIR"
strata="$STRATA_BIN_DIR/strata"

if [[ ! -x "$strata" ]]; then
    curl -fsSL "$STRATA_FEED/install.sh" -o "$STRATA_DATA_DIR/install.sh"
    echo "d67f9fb21904dad2f19909452e67b79ba7f0fc93454b9447c3a02b91fc0002e4  $STRATA_DATA_DIR/install.sh" | sha256sum -c -
    sh "$STRATA_DATA_DIR/install.sh"
fi

# First launch downloads the model and engine, tunes, then starts the API.
"$strata" launch --feed "$STRATA_UPDATE_FEED" --data-dir "$STRATA_DATA_DIR" \
    --family qwen4-35b-a3b --model Compact --context 8192 --parallel 1 \
    --vision off --loop off --effort off --tune quick \
    --access local --port 8080 --no-api-key --yes --no-tui

# Verify the exact Compact v3 weights (not the older Compact pack).
model=$(find "$STRATA_DATA_DIR" -type f -iname '*compact*v3*.strata' -print -quit)
if [[ -z "$model" ]]; then
    echo 'Compact v3 file not found; do not start evaluation.' >&2
    exit 1
fi
echo "8719b8a8062958b26345759020c6f72317ef1a1acd83df2387ca032cf226cbf7  $model" | sha256sum -c -
curl -fsS http://127.0.0.1:8080/v1/models
printf '\n'

#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
data/strata-0.2.30/bin/strata launch --data-dir "$PWD/data/strata-0.2.30" --stop

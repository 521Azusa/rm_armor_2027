#!/usr/bin/env bash
set -eu
project="$(cd -- "$(dirname -- "$0")" && pwd)"
exec "$project/run.sh" hik --show --team red --digit 4,7 --view rotor --exposure 10000 --gain 8.0 "$@"

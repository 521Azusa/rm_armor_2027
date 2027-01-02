#!/usr/bin/env bash
set -eu
project="$(cd -- "$(dirname -- "$0")" && pwd)"
exec "$project/run.sh" 0 --show --camera-size 640x480 --team red --digit 4,7 --view pose "$@"

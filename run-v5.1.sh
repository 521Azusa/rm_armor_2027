#!/usr/bin/env bash
set -eu
project="$(cd -- "$(dirname -- "$0")" && pwd)"
exec "$project/run-v5.sh" --motion moving "$@"

#!/usr/bin/env sh
# Thin POSIX wrapper around `paper/reproduce.py` using the active Python interpreter.
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mode=check
while [ "$#" -gt 0 ]; do
  case "$1" in
    --quick|check) mode=check; shift ;;
    --plots-only|plots) mode=plots; shift ;;
    --full|full) mode=full; shift ;;
    --benchmark|benchmark) mode=benchmark; shift ;;
    --system) shift ;;
    *) break ;;
  esac
done
exec "${PYTHON:-python3}" "$base/paper/reproduce.py" "$mode" "$@"

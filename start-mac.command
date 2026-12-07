#!/bin/bash
# Disco Dasco Song Analyzer: double-click this file. The first time takes a few minutes (it installs everything).
cd "$(dirname "$0")" || exit 1
if ! command -v python3 >/dev/null; then
  echo "Python is not installed yet. Get it from https://www.python.org/downloads/ and double-click this file again."
  read -r -p "Press Enter to close."; exit 1
fi
if [ ! -x .venv/bin/python ]; then
  echo "First start: installing. This takes a few minutes..."
  python3 -m venv .venv && .venv/bin/python -m pip install --quiet --upgrade pip && .venv/bin/python -m pip install --quiet -e . \
    || { echo "Something went wrong while installing. Scroll up to see the error."; read -r -p "Press Enter to close."; exit 1; }
fi
.venv/bin/python -m dasco_analyze

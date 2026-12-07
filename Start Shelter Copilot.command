#!/bin/bash
# Double-click to start Shelter Copilot. The first start installs four small packages (about a minute).
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null 2>&1; then
  echo "Shelter Copilot needs Python 3. Install it from https://www.python.org/downloads/ and double-click this file again."
  read -n 1 -s -r -p "Press any key to close."; exit 1
fi
if [ ! -x local_app/.venv/bin/python ]; then
  echo "First start: setting up (about a minute)…"
  python3 -m venv local_app/.venv && local_app/.venv/bin/pip install -q --upgrade pip && local_app/.venv/bin/pip install -q -r local_app/requirements.txt || {
    echo "Setup failed. Check your internet connection and try again."; read -n 1 -s -r; exit 1; }
fi
echo "Opening Shelter Copilot in your browser. Keep this window open while you use it; close it to stop."
local_app/.venv/bin/python local_app/server.py

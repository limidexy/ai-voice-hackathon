#!/bin/zsh

cd -- "$(dirname -- "$0")" || exit 1
lsof -ti :8000 | xargs kill 2>/dev/null
(sleep 4 && open "http://localhost:8000") &
exec .venv/bin/python -u server.py

#!/bin/zsh
cd "$(dirname "$0")" || exit 1
(sleep 1 && open "http://127.0.0.1:8767") &
exec .venv/bin/python dsp_web.py

#!/bin/bash
# Round 7 analysis: run every script in order (from anywhere; Git Bash on the repository worktree).
set -e
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8
PY="/c/Program Files/LibreOffice/program/python.exe"
for s in e4_wordmix e3_noevidence e5_fiqa e6_prompt2 mxbai_traindev summary7; do
  "$PY" "paper/analysis/round7/$s.py"
done

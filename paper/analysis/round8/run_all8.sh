#!/bin/bash
# Round 8 analysis: run every script in order (from anywhere; Git Bash on the repository worktree). No model is called.
# Rerun the whole script when more result files appear (stock end-to-end models, FiQA minilm sweep, E10 cross-encoder gate / minilm rerank).
set -e
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$(pwd -W);C:/Users/Amaan/.virtualenvs/DocMind-AI-eval-ZDIzRjsJ/Lib/site-packages" OMP_NUM_THREADS=2 PYTHONIOENCODING=utf-8
PY="/c/Program Files/LibreOffice/program/python.exe"
for s in e7_missing_evidence e8_stock_sweeps e8_endtoend e10_fiqa e9_verified summary8; do
  "$PY" "paper/analysis/round8/$s.py"
done

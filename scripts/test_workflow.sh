#!/usr/bin/env bash
set -euo pipefail
python -m compileall -q scripts tests/workflow
python -m pytest -q tests/workflow
python scripts/self_test.py

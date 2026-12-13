#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ ! -x .demo-venv/bin/python ]]; then
  python3.12 -m venv .demo-venv
fi
if ! .demo-venv/bin/python -c 'import fastapi, sqlalchemy, xgboost, pandas, yaml, joblib, uvicorn' 2>/dev/null; then
  .demo-venv/bin/python -m pip install -r requirements-demo.txt
fi
exec .demo-venv/bin/python -m fraud_detection.demo.run "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m sira.cli.main evaluate --config configs/evaluate_api.yaml "$@"

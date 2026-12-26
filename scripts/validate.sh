#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m sira.cli.main validate --data data/SIRA-Bench

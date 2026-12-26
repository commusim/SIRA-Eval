.PHONY: install test lint validate plan

install:
	python -m pip install -e ".[dev]"

test:
	python -m pytest

lint:
	python -m ruff check sira tests

validate:
	python -m sira.cli.main validate --data data/SIRA-Bench

plan:
	python -m sira.cli.main evaluate --config configs/evaluate_api.yaml --stage plan

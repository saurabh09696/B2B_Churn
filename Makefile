.PHONY: setup generate dbt train score test test-unit test-integration test-leakage lint api

PYTHON ?= python
SCALE ?= thin
SEED ?= 42

setup:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt -r requirements-dev.txt
	.venv/bin/pip install --no-deps -e .

generate:
	$(PYTHON) -m data_generator.run --scale $(SCALE) --seed $(SEED)

dbt:
	dbt build --project-dir dbt --profiles-dir dbt

train:
	$(PYTHON) -m churn.train

score:
	$(PYTHON) -m churn.score

test-unit:
	pytest tests/unit -v

test-integration:
	pytest tests/integration -v

test-leakage:
	pytest tests/leakage -v

test:
	pytest -v

lint:
	ruff check .

api:
	uvicorn api.main:app --reload

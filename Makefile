.PHONY: setup setup-tabular setup-llm setup-serving lint format test ui mlflow wizard run dry-run serve docker-up docker-down

CONFIG ?= configs/runs/dry_run.yaml
CONDA_ENV ?= ml
RUN = conda run --no-capture-output -n $(CONDA_ENV)

setup:
	$(RUN) pip install -e ".[dev,wizard,serving]"

setup-tabular:
	$(RUN) pip install -e ".[dev,wizard,serving,tabular]"

setup-llm:
	$(RUN) pip install -e ".[dev,wizard,serving,llm]"

lint:
	$(RUN) ruff check src pipelines tests
	$(RUN) ruff format --check src pipelines tests

format:
	$(RUN) ruff format src pipelines tests

test:
	$(RUN) pytest

ui:
	$(RUN) forgeml ui --port 5000

mlflow:
	$(RUN) mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5001

wizard:
	$(RUN) forgeml wizard --port 5000

run:
	$(RUN) forgeml run --config $(CONFIG)

dry-run:
	$(RUN) forgeml run --config configs/runs/dry_run.yaml --dry-run

serve:
	$(RUN) forgeml serve --prod-dir prod --host 127.0.0.1 --port 5000

docker-up:
	docker compose -f docker/docker-compose.yml up --build

docker-down:
	docker compose -f docker/docker-compose.yml down

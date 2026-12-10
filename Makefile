PYTHON ?= python
SEED ?= 42

.PHONY: help install lint format test demo benchmark sweep export dashboard docker docker-pipeline sample screenshots demo-gif brand clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install:  ## Install the package with dev extras (editable)
	$(PYTHON) -m pip install -e '.[dev]'
	pre-commit install || true

lint:  ## Ruff lint + format check
	ruff check .
	ruff format --check .

format:  ## Apply ruff formatting and autofixes
	ruff format .
	ruff check --fix .

test:  ## Run the test suite
	pytest

demo:  ## Generate -> analyze -> evaluate -> report on the default seed
	swarmtrace run-all --seed $(SEED)

benchmark:  ## Robustness on held-out seeds -> out/benchmark.md
	swarmtrace benchmark

sweep:  ## Threshold sensitivity -> out/sweep.md
	swarmtrace sweep

export:  ## Analyst briefing + GEXF/GraphML -> out/
	swarmtrace export

dashboard:  ## Launch the Streamlit dashboard on :8501
	streamlit run dashboard/app.py --server.port 8501

docker:  ## Build and start the dashboard container on :8501
	docker compose up --build

docker-pipeline:  ## One-off containerised run-all writing to ./out
	mkdir -p out
	docker compose --profile pipeline run --rm pipeline

sample:  ## Regenerate the committed seed-42 sample (smaller world, < 5 MB)
	swarmtrace generate --seed 42 --out data/sample --n-organic 1200 --n-spike 200

screenshots:  ## Capture dashboard screenshots into docs/img (needs playwright)
	$(PYTHON) scripts/capture_screenshots.py

demo-gif:  ## Screenshots + docs/img/demo.gif (needs playwright + pillow)
	$(PYTHON) scripts/capture_screenshots.py --gif

brand:  ## Regenerate logo, banner and social preview in docs/img
	$(PYTHON) scripts/make_brand_assets.py --png

clean:  ## Remove build and run artefacts
	rm -rf out .pytest_cache .ruff_cache build dist src/*.egg-info

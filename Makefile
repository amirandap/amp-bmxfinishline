.DEFAULT_GOAL := help

PYTHON ?= python3
VENV ?= .venv
# The app has no login. HOST=0.0.0.0 opens it to other devices on the network.
HOST ?= 127.0.0.1
# CPU torch by default. For an NVIDIA GPU:
#   make setup TORCH_INDEX=https://download.pytorch.org/whl/cu132
TORCH_INDEX ?= https://download.pytorch.org/whl/cpu

BIN := $(VENV)/bin
UI := app/frontend
COMPOSE_POSTGRES := docker compose -f docker-compose.yml -f docker-compose.postgres.yml

.PHONY: help setup run dev build test lint demo onnx docker docker-postgres clean

help: ## Show this list
	@awk -F ':.*## ' '/^[a-z-]+:.*## / {printf "  \033[1m%-16s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: $(VENV)/.ready $(UI)/node_modules build ## Install everything and build the web UI

$(VENV)/.ready: pyproject.toml requirements/core.txt requirements/ml.txt requirements/dev.txt
	$(PYTHON) -c 'import sys; sys.exit(sys.version_info < (3, 11) and "Python 3.11 or newer is needed")'
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install torch torchvision --index-url $(TORCH_INDEX)
	$(BIN)/pip install -e '.[dev]'
	# Leave a single, headless cv2; requirements/ml.txt explains why
	$(BIN)/pip uninstall -y opencv-python
	$(BIN)/pip install --force-reinstall --no-deps opencv-python-headless
	touch $@

$(UI)/node_modules: $(UI)/package-lock.json
	npm --prefix $(UI) ci
	touch $@

run: $(VENV)/.ready ## Run the app on http://localhost:8000
	$(BIN)/uvicorn app.main:app --host $(HOST) --port 8000

dev: $(VENV)/.ready $(UI)/node_modules ## Run API (:8000) and web UI (:5173) with live reload
	@trap 'trap - EXIT INT TERM; kill 0' EXIT INT TERM; \
	$(BIN)/uvicorn app.main:app --reload --reload-dir app --port 8000 & \
	npm --prefix $(UI) run dev & \
	wait

build: $(UI)/node_modules ## Build the web UI into app/frontend/dist
	npm --prefix $(UI) run build

test: $(VENV)/.ready $(UI)/node_modules ## Run the backend and web UI tests
	$(BIN)/python -m pytest
	npm --prefix $(UI) test

lint: $(VENV)/.ready ## Check the Python code with ruff
	$(BIN)/ruff check .

demo: $(VENV)/.ready ## Make a sample race clip in data/demo_race.mp4
	$(BIN)/python scripts/make_demo_clip.py

onnx: $(VENV)/.ready ## Export yolov8n.onnx for demo.html
	$(BIN)/pip install onnx onnxslim onnxruntime
	$(BIN)/yolo export model=yolov8n.pt format=onnx imgsz=640 opset=17

docker: ## Build and run in Docker with SQLite
	docker compose up --build

docker-postgres: ## Build and run in Docker with PostgreSQL
	$(COMPOSE_POSTGRES) up --build

clean: ## Remove the virtualenv, node_modules and build output (keeps data/)
	rm -rf $(VENV) $(UI)/node_modules $(UI)/dist build *.egg-info .pytest_cache .ruff_cache

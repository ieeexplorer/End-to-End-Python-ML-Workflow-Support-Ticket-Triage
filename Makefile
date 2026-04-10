.PHONY: help install train serve test clean docker-build docker-run

help: ## Show this help message
	@echo 'Usage: make [target]'
	@echo ''
	@echo 'Targets:'
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  %-15s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install: ## Install dependencies
	pip install -r requirements.txt

train: ## Train the model
	python support_ticket_triage.py --n-samples 1500

serve: ## Start the API server
	uvicorn api:app --reload

test: ## Run tests
	pytest test_api.py -v

test-predict: ## Test model predictions
	python support_ticket_triage.py --predict-only

clean: ## Clean artifacts and cache
	rm -rf artifacts/ mlruns/ __pycache__/ *.pyc

docker-build: ## Build Docker image
	docker build -t support-triage .

docker-run: ## Run with Docker
	docker run -p 8000:8000 support-triage

docker-compose-up: ## Run with Docker Compose
	docker-compose up --build

notebook: ## Start Jupyter notebook
	jupyter notebook data_exploration.ipynb

mlflow-ui: ## Start MLflow UI
	mlflow ui
.PHONY: help setup infra-up infra-down train serve test

help:
	@echo "Fraud Detection Pipeline - Commands"
	@echo ""
	@echo "  make setup       - Install dependencies"
	@echo "  make infra-up    - Start Kafka, Redis, MLflow"
	@echo "  make infra-down  - Stop infrastructure"
	@echo "  make train       - Train fraud model"
	@echo "  make serve       - Start API server"
	@echo "  make producer    - Start transaction generator"
	@echo "  make test        - Run tests"

setup:
	pip install -r requirements.txt

infra-up:
	docker-compose up -d
	@echo "Services starting... Kafka: 9092, Redis: 6379, MLflow: 5000, Grafana: 3000"

infra-down:
	docker-compose down

train:
	python -m src.training.train_model

serve:
	uvicorn src.serving.server:app --host 0.0.0.0 --port 8000 --reload

producer:
	python -m src.data_generator.producer

consumer:
	python -m src.feature_engineering.consumer

test:
	pytest tests/ -v --cov=src

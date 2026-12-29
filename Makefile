.PHONY: install install-dev data feast materialize train metrics predict start-api test lint format clean all

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements-dev.txt

data:
	python src/data/make_dataset.py

feast:
	cd data/feature_store && feast apply

# Load features into the online store so /predict_churn/{id} works
materialize:
	cd data/feature_store && python -c "from datetime import datetime, timedelta; from feast import FeatureStore; FeatureStore('.').materialize(datetime.now()-timedelta(days=3650), datetime.now()+timedelta(days=1))"

train:
	python -m src.models.train_model

predict:
	python -m src.models.predict_model production

metrics:
	python -m src.visualization.visualize

start-api:
	uvicorn src.api.app:app --reload

test:
	python -m pytest tests/ --cov=src --cov-report=term-missing

lint:
	ruff check src tests
	black --check src tests

format:
	black src tests

all: data feast materialize train test

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache .coverage htmlcov

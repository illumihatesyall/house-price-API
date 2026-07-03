.PHONY: train run test docker-build docker-run

train:
	python train.py

run:
	uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload

test:
	python -m pytest tests/ -v

docker-build:
	docker build -t house-price-api .

docker-run:
	docker compose up

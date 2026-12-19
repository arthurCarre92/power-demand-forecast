.PHONY: install lint test run docker

install:
	python -m pip install -e ".[dev]"

lint:
	ruff check src tests scripts && ruff format --check src tests scripts

test:
	pytest

run:
	python -m power_forecast all

docker:
	docker build -t power-forecast .
	docker run --rm -v "$(PWD)/data:/app/data" -v "$(PWD)/reports:/app/reports" \
		-v "$(PWD)/models:/app/models" power-forecast all

IMAGE_NAME ?= bondforge
IMAGE_TAG ?= latest
PYTHON ?= python3

.PHONY: build run test bench lint

build:
	docker build -t $(IMAGE_NAME):$(IMAGE_TAG) .

run: build
	docker run --rm $(IMAGE_NAME):$(IMAGE_TAG)

test:
	pytest -q

bench:
	PYTHONPATH=src $(PYTHON) bench/run_bench.py --mode full

lint:
	ruff check src tests bench

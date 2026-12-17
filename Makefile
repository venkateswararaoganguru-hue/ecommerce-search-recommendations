.PHONY: install test evaluate run docker clean

install:
	pip install -r requirements-dev.txt

test:
	python -m pytest -q

evaluate:
	python -m app.evaluate --seed 42

run:
	uvicorn app.main:app --reload

docker:
	docker build -t ecommerce-search-recommendations .
	docker run --rm -p 8000:8000 ecommerce-search-recommendations

clean:
	rm -rf .pytest_cache **/__pycache__

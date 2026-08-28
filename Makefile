.PHONY: install generate train evaluate test run-backend run-frontend docker-up docker-down

install:
	pip install -r backend/requirements.txt

generate:
	python scripts/generate_dataset.py

train:
	python scripts/train_model.py

evaluate:
	python scripts/evaluate.py

test:
	pytest backend/tests/test_api.py

run-backend:
	uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

run-frontend:
	cd frontend && npm install && npm run dev

docker-up:
	docker-compose up --build -d

docker-down:
	docker-compose down

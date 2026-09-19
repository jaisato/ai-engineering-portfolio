.PHONY: up down ingest cli api demo eval lint

up:            ## Levanta Qdrant (y la API si usas compose completo)
	docker compose up -d qdrant

down:
	docker compose down

ingest:        ## Construye el índice a partir de data/raw/
	python -m src.ingest

cli:           ## CLI agéntica
	python -m src.ask --agent

api:           ## API FastAPI en local
	uvicorn src.api:app --reload --port 8000

demo:          ## Demo Gradio
	python app.py

eval:          ## Evaluación RAGAS (modo agéntico)
	python -m eval.evaluate --mode agent

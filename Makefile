.PHONY: data train evaluate test lint app space

data:      ## raw -> interim -> processed + préprocesseur
	uv run python -m utils.preprocessing

train:     ## entraîne les 3 modèles -> models/v1/
	uv run python -m models.train_model

evaluate:  ## évalue le meilleur modèle sur le test
	uv run python -m models.evaluate

test:      ## tests unitaires
	uv run pytest -v

lint:      ## style et erreurs courantes
	uv run ruff check .

app:       ## lance l'interface Gradio en local
	uv run python app.py

space:     ## prépare le dossier space/ pour Hugging Face
	uv run python scripts/export_space.py

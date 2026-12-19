# PrediMBDS

API de prédiction (iris) pour le TP DevOps M2 MBDS. Code écrit pour le TP, non fourni par le cours.

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python train.py          # produit model/ (non versionné)
ruff check . && python -m pytest -q
uvicorn api:app          # POST /predict, GET /health
```

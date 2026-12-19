from functools import lru_cache

import joblib
from fastapi import FastAPI
from pydantic import BaseModel

from train import MODEL_PATH

app = FastAPI(title="PrediMBDS")


class Features(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@lru_cache
def load_model() -> dict:
    return joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(f: Features) -> dict:
    bundle = load_model()
    x = [[f.sepal_length, f.sepal_width, f.petal_length, f.petal_width]]
    idx = int(bundle["model"].predict(x)[0])
    return {"classe": bundle["classes"][idx]}

"""Serve the ONNX malaria cell classifier. No PyTorch needed."""
import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from src.preprocess import preprocess

MODELS = Path(__file__).resolve().parent.parent / "models"
STATIC = Path(__file__).resolve().parent / "static"
MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 4_000_000  # single-cell crops are far smaller than this
DISCLAIMER = "Screening aid only, not a diagnosis."


class Health(BaseModel):
    status: str
    model: str


class Prediction(BaseModel):
    probability: float
    parasitized: bool
    threshold: float
    disclaimer: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup, so a missing model fails the deploy and not the first request.
    app.state.meta = json.loads((MODELS / "metadata.json").read_text())
    app.state.session = ort.InferenceSession(
        str(MODELS / "malaria.onnx"), providers=["CPUExecutionProvider"]
    )
    yield


app = FastAPI(title="Malaria cell classifier", description=DISCLAIMER, lifespan=lifespan)


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health(request: Request) -> Health:
    return Health(status="ok", model=request.app.state.meta["model"])


def read_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data), formats=["PNG", "JPEG"])
        if img.width * img.height > MAX_PIXELS:
            raise HTTPException(413, "Image dimensions too large; upload a single-cell crop.")
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(400, "Could not read the file as a PNG or JPEG image.")
    return img


# A plain def runs in FastAPI's threadpool, so inference doesn't block the event loop.
@app.post("/predict")
def predict(request: Request, file: Annotated[UploadFile, File()]) -> Prediction:
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 5 MB.")

    meta = request.app.state.meta
    x = preprocess(read_image(data), meta["input_size"])[None]
    output = request.app.state.session.run(["probability"], {"image": x})[0]
    probability = float(output.reshape(-1)[0])

    return Prediction(
        probability=probability,
        parasitized=probability >= meta["threshold"],
        threshold=meta["threshold"],
        disclaimer=DISCLAIMER,
    )

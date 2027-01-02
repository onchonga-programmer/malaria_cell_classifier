import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import MAX_BYTES, app
from src.preprocess import preprocess


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # the context manager runs the lifespan
        yield c


def png(size=(120, 140), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, "pink").save(buf, format="PNG")
    return buf.getvalue()


def post(client, data: bytes):
    return client.post("/predict", files={"file": ("cell.png", data, "image/png")})


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": "mobilenet_v2"}


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L"])
def test_predict(client, mode):
    r = post(client, png(mode=mode))
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["parasitized"] == (body["probability"] >= body["threshold"])


@pytest.mark.parametrize(
    "data, status",
    [
        (b"not an image", 400),
        (b"", 400),
        (png()[:60], 400),
        (b"0" * (MAX_BYTES + 1), 413),
        (png(size=(2100, 2100)), 413),
    ],
)
def test_bad_uploads(client, data, status):
    assert post(client, data).status_code == status


def test_preprocess_shape_and_padding():
    x = preprocess(Image.new("RGB", (50, 100), "white"), 224)
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    assert x[:, 112, 0].max() == 0.0  # black side padding
    assert x[:, 112, 112].min() == 1.0


def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Malaria cell classifier" in r.text

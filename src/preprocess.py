"""Preprocessing shared by training and serving. No PyTorch imports here."""
import numpy as np
from PIL import Image


def preprocess(img: Image.Image, size: int = 128) -> np.ndarray:
    """Pad to square (black), resize, scale to [0, 1]. Returns a CHW float32 array."""
    img = img.convert("RGB")
    side = max(img.size)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    canvas = canvas.resize((size, size), Image.Resampling.BILINEAR)
    x = np.asarray(canvas, dtype=np.float32) / 255.0
    return x.transpose(2, 0, 1)

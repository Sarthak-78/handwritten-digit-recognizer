"""Shared digit image preprocessing for Streamlit and FastAPI inference."""

from __future__ import annotations

import numpy as np
from PIL import Image


def preprocess_digit(image: np.ndarray | Image.Image) -> np.ndarray | None:
    """Convert a dark-on-light canvas image into a normalized (28, 28) float32 array.

    Matches the MNIST preprocessing pipeline:
    crop bounding box -> pad to square -> invert -> resize (20, 20) LANCZOS ->
    pad 4 px border to (28, 28) -> scale to [0.0, 1.0].

    Returns None when the canvas has no foreground strokes.
    """
    if isinstance(image, Image.Image):
        pil_img = image
    else:
        arr_in = np.asarray(image, dtype=np.uint8)
        if arr_in.ndim == 3 and arr_in.shape[2] == 4:
            pil_img = Image.fromarray(arr_in, mode="RGBA")
        else:
            pil_img = Image.fromarray(arr_in)

    if pil_img.mode == "RGBA":
        white_bg = Image.new("RGBA", pil_img.size, (255, 255, 255, 255))
        gray_img = Image.alpha_composite(white_bg, pil_img).convert("L")
    else:
        gray_img = pil_img.convert("L")

    gray = np.asarray(gray_img, dtype=np.uint8)
    ys, xs = np.where(gray < 250)
    if ys.size == 0:
        return None

    upper = max(0, int(ys.min()) - 1)
    lower = min(gray.shape[0], int(ys.max()) + 2)
    left = max(0, int(xs.min()) - 1)
    right = min(gray.shape[1], int(xs.max()) + 2)
    cropped = gray[upper:lower, left:right]

    height, width = cropped.shape
    size = max(height, width)
    pad_h = size - height
    pad_w = size - width
    squared = np.pad(
        cropped,
        ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)),
        mode="constant",
        constant_values=255,
    )

    inverted = 255 - squared
    resized = Image.fromarray(inverted, mode="L").resize(
        (20, 20), resample=Image.Resampling.LANCZOS
    )
    padded = np.pad(
        np.asarray(resized, dtype=np.uint8),
        ((4, 4), (4, 4)),
        mode="constant",
        constant_values=0,
    )
    return padded.astype(np.float32) / 255.0

"""Lightweight FastAPI + ONNX Runtime server for MNIST digit recognition."""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel

from preprocess import preprocess_digit

BASE_DIR = Path(__file__).resolve().parent
ONNX_PATH = BASE_DIR / "best_model.onnx"
INDEX_PATH = BASE_DIR / "static" / "index.html"


def _create_session() -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(ONNX_PATH),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


session = _create_session()
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

app = FastAPI(title="MNIST Digit Recognizer")


class PredictRequest(BaseModel):
    image: str


def _decode_data_url(data_url: str) -> Image.Image:
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw = base64.b64decode(payload, validate=True)
        return Image.open(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image payload") from exc


def _encode_preview(processed: np.ndarray) -> str:
    uint8_img = np.clip(processed * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(uint8_img, mode="L").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(INDEX_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    pil_img = _decode_data_url(req.image)
    processed = preprocess_digit(pil_img)
    if processed is None:
        raise HTTPException(
            status_code=400,
            detail="Canvas is blank. Please draw a digit from 0 to 9.",
        )

    tensor = processed[np.newaxis, np.newaxis, :, :]
    t0 = time.perf_counter()
    logits = session.run([output_name], {input_name: tensor})[0][0]
    inference_ms = (time.perf_counter() - t0) * 1000.0

    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    probs = (exp / np.sum(exp)).astype(float)

    prediction = int(np.argmax(probs))
    return {
        "prediction": prediction,
        "confidence": float(probs[prediction]),
        "probabilities": probs.tolist(),
        "inference_ms": round(inference_ms, 2),
        "processed_image": _encode_preview(processed),
    }

"""Export the trained PyTorch CNNModel to a single self-contained ONNX file."""

from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort
import torch

from model import CNNModel


def export_model(
    weights_path: str = "best_model.pth",
    onnx_path: str = "best_model.onnx",
) -> None:
    model = CNNModel(1)
    model.load_state_dict(
        torch.load(weights_path, map_location="cpu", weights_only=True)
    )
    model.eval()

    dummy_input = torch.randn(1, 1, 28, 28, dtype=torch.float32)
    with torch.no_grad():
        torch_out = model(dummy_input).numpy()

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_out = session.run(["logits"], {"input": dummy_input.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - onnx_out)))
    if not np.allclose(torch_out, onnx_out, atol=1e-5):
        raise RuntimeError(f"ONNX parity check failed (max_diff={max_diff})")

    print(f"Exported {onnx_path} successfully (max_diff={max_diff:.2e})")


if __name__ == "__main__":
    export_model()

"""Model names, backend routing, and backend-specific device defaults."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OnnxModelSpec:
    repository: str
    description: str
    int8_data_files: tuple[str, ...] = ()
    float32_data_files: tuple[str, ...] = ("encoder-model.onnx.data",)


ONNX_MODELS = {
    "fluid-speech-pro": OnnxModelSpec(
        "FluidVoice-Labs/fluid-speech-pro-onnx",
        "Fluid Speech Pro; English, Russian, Ukrainian + 22 languages",
        ("encoder-model.int8.onnx.data", "decoder_joint-model.int8.onnx.data"),
        ("encoder-model.onnx.data", "decoder_joint-model.onnx.data"),
    ),
    "parakeet": OnnxModelSpec(
        "istupakov/parakeet-tdt-0.6b-v3-onnx",
        "NVIDIA Parakeet TDT 0.6B v3; English, Russian, Ukrainian + 22 languages",
    ),
}


def resolve_device(model: str, device: str) -> str:
    if device == "auto":
        return "cpu" if model in ONNX_MODELS else "cuda"
    return device

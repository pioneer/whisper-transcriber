"""CPU ONNX transcription with bounded audio buffers and absolute timestamps."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import av
import numpy as np
import numpy.typing as npt

from .config import TranscriptionConfig
from .models import ONNX_MODELS
from .transcriber import (
    Segment,
    TranscriptionError,
    TranscriptionInfo,
    UnsupportedComputeTypeError,
    _classify_load_error,
)

if TYPE_CHECKING:
    from onnx_asr.adapters import TextResultsAsrAdapter

SAMPLE_RATE = 16_000


def _model_directory(model: str) -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    return cache / "whisper-transcriber" / model


def _model_files(model: str, quantization: str | None) -> list[str]:
    suffix = ".int8" if quantization else ""
    spec = ONNX_MODELS[model]
    return [
        "config.json",
        "vocab.txt",
        f"encoder-model{suffix}.onnx",
        f"decoder_joint-model{suffix}.onnx",
        *(spec.int8_data_files if quantization else spec.float32_data_files),
    ]


def is_model_cached(model: str, compute_type: str = "int8") -> bool:
    directory = _model_directory(model)
    return all(
        (directory / name).is_file()
        for name in _model_files(model, "int8" if compute_type == "int8" else None)
    )


def load_model(config: TranscriptionConfig) -> TextResultsAsrAdapter:
    import onnx_asr
    from huggingface_hub import snapshot_download

    if config.device != "cpu":
        raise TranscriptionError(
            "Fluid Speech Pro and Parakeet currently support --device=cpu or auto only. "
            "Use --device=cpu; select a Whisper model for CUDA."
        )
    if config.compute_type not in {"int8", "float32"}:
        raise UnsupportedComputeTypeError("ONNX models support --compute-type=int8 or float32.")
    quantization = "int8" if config.compute_type == "int8" else None
    files = _model_files(config.model, quantization)
    try:
        # A plain local directory also works with ORT versions that reject HF cache symlinks.
        directory = _model_directory(config.model)
        if not is_model_cached(config.model, config.compute_type):
            snapshot_download(
                ONNX_MODELS[config.model].repository,
                local_dir=directory,
                allow_patterns=files,
            )
        return onnx_asr.load_model(
            "nemo-conformer-tdt",
            directory,
            quantization=quantization,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise _classify_load_error(exc, "cpu") from exc


def _audio_chunks(
    path: Path, start_time: float, chunk_seconds: int
) -> Iterator[tuple[float, npt.NDArray[np.float32]]]:
    skip_samples = round(start_time * SAMPLE_RATE)
    buffer = np.empty(chunk_seconds * SAMPLE_RATE, dtype=np.float32)
    filled = 0
    position = 0
    with av.open(str(path)) as container:
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)

        def append(frame: av.AudioFrame) -> Iterator[tuple[float, npt.NDArray[np.float32]]]:
            nonlocal position, filled
            samples = frame.to_ndarray().reshape(-1)
            skipped = min(len(samples), max(0, skip_samples - position))
            position += skipped
            samples = samples[skipped:]
            while len(samples):
                count = min(len(buffer) - filled, len(samples))
                buffer[filled : filled + count] = samples[:count]
                samples = samples[count:]
                filled += count
                position += count
                if filled == len(buffer):
                    yield (position - filled) / SAMPLE_RATE, buffer.copy()
                    filled = 0

        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                yield from append(resampled)
        for resampled in resampler.resample(None):
            yield from append(resampled)
    if filled:
        yield (position - filled) / SAMPLE_RATE, buffer[:filled].copy()


def transcribe(
    path: Path,
    config: TranscriptionConfig,
    model: TextResultsAsrAdapter | None = None,
    start_time: float = 0.0,
) -> tuple[Iterator[Segment], TranscriptionInfo]:
    import onnx_asr

    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise TranscriptionError("The media file has no audio stream.")
            stream = container.streams.audio[0]
            duration = (
                container.duration / av.time_base
                if container.duration is not None
                else float(stream.duration * stream.time_base)
                if stream.duration is not None and stream.time_base is not None
                else 0.0
            )
        if model is None:
            model = load_model(config)
        if config.vad_filter:
            vad = onnx_asr.load_vad("silero", providers=["CPUExecutionProvider"])
            recognizer = model.with_vad(vad, batch_size=1, max_speech_duration_s=20)
        else:
            recognizer = None
    except TranscriptionError:
        raise
    except Exception as exc:
        raise _classify_load_error(exc, "cpu", stage="starting transcription") from exc

    def segments() -> Iterator[Segment]:
        try:
            for offset, samples in _audio_chunks(path, start_time, 60 if config.vad_filter else 20):
                if recognizer is not None:
                    for segment in recognizer.recognize(samples, sample_rate=SAMPLE_RATE):
                        yield Segment(
                            start=offset + segment.start,
                            end=offset + segment.end,
                            text=segment.text,
                        )
                else:
                    yield Segment(
                        offset,
                        offset + len(samples) / SAMPLE_RATE,
                        model.recognize(samples, sample_rate=SAMPLE_RATE),
                    )
        except Exception as exc:
            raise _classify_load_error(exc, "cpu", stage="transcribing") from exc

    return segments(), TranscriptionInfo("multilingual", None, duration)

"""ONNX backend contracts without network access or model inference."""

from __future__ import annotations

import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from whisper_transcriber import onnx_backend
from whisper_transcriber.config import TranscriptionConfig
from whisper_transcriber.transcriber import Segment, TranscriptionError, transcribe


def _wav(path: Path, duration: float, rate: int = 16_000, channels: int = 1) -> Path:
    samples = np.full((round(duration * rate), channels), 8192, dtype="<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(samples.tobytes())
    return path


def test_audio_chunks_resample_stereo_and_resume_at_exact_sample(tmp_path: Path) -> None:
    path = _wav(tmp_path / "stereo.wav", 2.75, rate=48_000, channels=2)
    chunks = list(onnx_backend._audio_chunks(path, start_time=0.25, chunk_seconds=1))
    assert [offset for offset, _ in chunks] == [0.25, 1.25, 2.25]
    assert [samples.shape for _, samples in chunks] == [(16_000,), (16_000,), (8_000,)]
    for _, samples in chunks:
        assert samples.dtype == np.float32
        np.testing.assert_allclose(samples, 0.25 * np.sqrt(2), atol=1e-5)
    assert list(onnx_backend._audio_chunks(path, start_time=3, chunk_seconds=1)) == []


@pytest.mark.parametrize("model_name", ["fluid-speech-pro", "parakeet"])
def test_onnx_transcription_streams_absolute_timestamps_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_name: str
) -> None:
    path = _wav(tmp_path / "long.wav", 65.5)
    vad = MagicMock()
    monkeypatch.setattr("onnx_asr.load_vad", lambda *args, **kwargs: vad)
    model = MagicMock()
    model.with_vad.return_value.recognize.side_effect = [
        iter([SimpleNamespace(start=1.0, end=2.0, text="Перший")]),
        iter([SimpleNamespace(start=0.1, end=0.5, text="second")]),
    ]
    config = TranscriptionConfig(model=model_name)
    segments, info = transcribe(path, config, model=model, start_time=2.5)
    assert info.duration == pytest.approx(65.5)
    assert info.language_probability is None
    model.with_vad.return_value.recognize.assert_not_called()
    assert list(segments) == [Segment(3.5, 4.5, "Перший"), Segment(62.6, 63.0, "second")]
    model.with_vad.assert_called_once_with(vad, batch_size=1, max_speech_duration_s=20)
    calls = model.with_vad.return_value.recognize.call_args_list
    assert [len(call.args[0]) for call in calls] == [960_000, 48_000]


def test_onnx_without_vad_and_lazy_errors(tmp_path: Path) -> None:
    path = _wav(tmp_path / "sample.wav", 21)
    model = MagicMock()
    model.recognize.side_effect = ["hello", RuntimeError("decoder failed")]
    segments, _ = transcribe(
        path, TranscriptionConfig(model="fluid-speech-pro", vad_filter=False), model=model
    )
    assert next(segments) == Segment(0.0, 20.0, "hello")
    with pytest.raises(TranscriptionError, match="decoder failed"):
        next(segments)


@pytest.mark.parametrize("model_name", ["fluid-speech-pro", "parakeet"])
def test_download_selection_cache_and_cpu_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_name: str
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    download = MagicMock()
    constructor = MagicMock()
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    monkeypatch.setattr("onnx_asr.load_model", constructor)
    config = TranscriptionConfig(model=model_name)
    assert config.device == "cpu"
    assert config.compute_type == "int8"
    onnx_backend.load_model(config)
    kwargs = download.call_args.kwargs
    assert "encoder-model.int8.onnx" in kwargs["allow_patterns"]
    assert "encoder-model.onnx" not in kwargs["allow_patterns"]
    assert constructor.call_args.kwargs == {
        "quantization": "int8",
        "providers": ["CPUExecutionProvider"],
    }

    directory = tmp_path / "whisper-transcriber" / model_name
    directory.mkdir(parents=True)
    for name in kwargs["allow_patterns"]:
        (directory / name).write_bytes(b"model")
    assert onnx_backend.is_model_cached(model_name)
    download.reset_mock()
    onnx_backend.load_model(config)
    download.assert_not_called()
    assert not onnx_backend.is_model_cached(model_name, "float32")
    if model_name == "fluid-speech-pro":
        (directory / "encoder-model.int8.onnx.data").unlink()
        assert not onnx_backend.is_model_cached(model_name)


def test_onnx_rejects_unsupported_device_and_precision() -> None:
    with pytest.raises(TranscriptionError, match="--device=cpu"):
        onnx_backend.load_model(TranscriptionConfig(model="fluid-speech-pro", device="cuda"))
    with pytest.raises(TranscriptionError, match="int8 or float32"):
        onnx_backend.load_model(
            TranscriptionConfig(model="fluid-speech-pro", compute_type="float16")
        )

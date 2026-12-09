"""Centralized configuration and defaults for whisper-transcriber."""

from __future__ import annotations

import os
from dataclasses import dataclass

from .models import ONNX_MODELS, resolve_device

#: Supported media file extensions (video and audio).
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mkv", ".webm", ".mp3", ".wav", ".m4a", ".avi"}
)

DEFAULT_MODEL = "fluid-speech-pro"
# ONNX models use CPU; Whisper models retain their CUDA default.
DEFAULT_DEVICE = "auto"
# int8_float16 needs compute capability >= 7.0 (Turing+). Pascal cards like the
# GTX 1050 Ti (6.1) only support float16-free compute types efficiently, so
# int8_float32 is the fastest type that works everywhere; override with
# --compute-type=int8_float16 on newer GPUs.
DEFAULT_COMPUTE_TYPE = "int8_float32"
DEFAULT_BEAM_SIZE = 5
DEFAULT_VAD_FILTER = True
# None means "automatic language detection".
DEFAULT_LANGUAGE: str | None = None
DEFAULT_MULTILINGUAL = False
# Allow CPU fallback when CUDA is unavailable or stalled OOM retries are exhausted.
DEFAULT_CPU_FALLBACK = True
DEFAULT_CUDA_RETRIES = 2

# Where videos downloaded from a URL are saved.
DEFAULT_VIDEO_DOWNLOAD_DIR = "~/Video"
# Command used to download a video URL. ``{url}`` and ``{output}`` are
# substituted with the source URL and the destination output template.
DEFAULT_VIDEO_DOWNLOAD_COMMAND = "yt-dlp -o {output} {url}"
# Browser from which to extract cookies for video downloads (e.g. "firefox",
# "chrome", "brave", "edge", "safari").
DEFAULT_COOKIES_FROM_BROWSER: str | None = None
# Path to a Netscape-format cookies.txt file for video downloads.
DEFAULT_COOKIES_FILE: str | None = None
# Whether to delete a downloaded video once it has been transcribed.
DEFAULT_DELETE_VIDEO = True

# Default parameters for AI summarization.
DEFAULT_SUMMARY_MODEL = "gpt-4o-mini"
DEFAULT_SUMMARY_BASE_URL = "https://api.openai.com/v1"
DEFAULT_SUMMARY_CHUNK_SIZE = 40_000
DEFAULT_SUMMARY_LANGUAGE: str | None = None
DEFAULT_DISPLAY_SUMMARY = True
DEFAULT_SUMMARIZE = False
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


def resolve_delete_video(override: bool | None) -> bool:
    """Resolve command-line preference before environment and built-in default."""
    if override is not None:
        return override
    value = os.environ.get("DELETE_VIDEO")
    if value is None:
        return DEFAULT_DELETE_VIDEO
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError("DELETE_VIDEO must be true/false, yes/no, on/off, or 1/0.")


@dataclass(frozen=True, slots=True)
class TranscriptionConfig:
    """All tunable parameters for a single transcription run."""

    model: str = DEFAULT_MODEL
    device: str = DEFAULT_DEVICE
    compute_type: str = DEFAULT_COMPUTE_TYPE
    beam_size: int = DEFAULT_BEAM_SIZE
    vad_filter: bool = DEFAULT_VAD_FILTER
    language: str | None = DEFAULT_LANGUAGE
    multilingual: bool = DEFAULT_MULTILINGUAL

    def __post_init__(self) -> None:
        object.__setattr__(self, "device", resolve_device(self.model, self.device))
        if self.model in ONNX_MODELS and self.compute_type == DEFAULT_COMPUTE_TYPE:
            object.__setattr__(self, "compute_type", "int8")


@dataclass(frozen=True, slots=True)
class SummaryConfig:
    """Tunable parameters for AI summarization."""

    model: str = DEFAULT_SUMMARY_MODEL
    base_url: str = DEFAULT_SUMMARY_BASE_URL
    api_key: str | None = None
    system_prompt: str | None = None
    chunk_size: int = DEFAULT_SUMMARY_CHUNK_SIZE
    language: str | None = DEFAULT_SUMMARY_LANGUAGE
    display: bool = DEFAULT_DISPLAY_SUMMARY

"""Invoke entry points. Thin wrappers around ``whisper_transcriber.cli``.

Run with e.g.:
    uv run inv transcribe path/to/file.mp4
    uv run inv transcribe path/to/file.mp4 --language=uk
    uv run inv diagnose
    uv run inv test
"""

from __future__ import annotations

import os
import sys

from invoke import Context, task

from whisper_transcriber.config import (
    DEFAULT_BEAM_SIZE,
    DEFAULT_COMPUTE_TYPE,
    DEFAULT_COOKIES_FILE,
    DEFAULT_COOKIES_FROM_BROWSER,
    DEFAULT_CPU_FALLBACK,
    DEFAULT_CUDA_RETRIES,
    DEFAULT_DEVICE,
    DEFAULT_DISPLAY_SUMMARY,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MODEL,
    DEFAULT_MULTILINGUAL,
    DEFAULT_SUMMARIZE,
    DEFAULT_SUMMARY_LANGUAGE,
    DEFAULT_SUMMARY_MODEL,
    DEFAULT_VIDEO_DOWNLOAD_COMMAND,
    DEFAULT_VIDEO_DOWNLOAD_DIR,
)
from whisper_transcriber.diagnostics import cuda_library_dirs
from whisper_transcriber.models import ONNX_MODELS, resolve_device


def _ensure_cuda_ld_library_path(device: str) -> None:
    """Re-exec this process with LD_LIBRARY_PATH set for the project-local
    CUDA libraries (nvidia-cublas-cu12 / nvidia-cudnn-cu12), if needed.

    This must happen *before* faster-whisper/CTranslate2 is imported: the
    dynamic linker only reads LD_LIBRARY_PATH once, at process start.
    """
    if device != "cuda":
        return

    lib_dirs = cuda_library_dirs()
    if not lib_dirs:
        return

    current = os.environ.get("LD_LIBRARY_PATH", "")
    current_parts = [p for p in current.split(":") if p]
    missing = [d for d in lib_dirs if d not in current_parts]
    if not missing:
        return

    os.environ["LD_LIBRARY_PATH"] = ":".join(missing + current_parts)
    os.execv(sys.executable, [sys.executable, *sys.argv])


def _delete_video_override(delete_video: bool, keep_video: bool) -> bool | None:
    if delete_video and keep_video:
        print("Error: --delete-video and --keep-video cannot be used together.", file=sys.stderr)
        raise SystemExit(1)
    if keep_video:
        return False
    return True if delete_video else None


@task(
    help={
        "model": f"Model name (default: {DEFAULT_MODEL}). Run `uv run inv models` to list.",
        "device": "auto (default): CPU for ONNX, CUDA for Whisper; or cpu/cuda.",
        "compute-type": "ONNX: int8 (default) or float32. Whisper: int8_float32 by default.",
    }
)
def transcribe(
    c: Context,
    file: str,
    model: str = DEFAULT_MODEL,
    device: str = DEFAULT_DEVICE,
    compute_type: str = DEFAULT_COMPUTE_TYPE,
    language: str | None = None,
    beam_size: int = DEFAULT_BEAM_SIZE,
    video_download_dir: str = DEFAULT_VIDEO_DOWNLOAD_DIR,
    video_download_command: str = DEFAULT_VIDEO_DOWNLOAD_COMMAND,
    cookies_from_browser: str | None = DEFAULT_COOKIES_FROM_BROWSER,
    cookies: str | None = DEFAULT_COOKIES_FILE,
    delete_video: bool = False,
    cpu_fallback: bool = DEFAULT_CPU_FALLBACK,
    summarize: bool = DEFAULT_SUMMARIZE,
    summary_model: str = DEFAULT_SUMMARY_MODEL,
    summary_api_key: str | None = None,
    summary_base_url: str | None = None,
    summary_prompt: str | None = None,
    summary_language: str | None = DEFAULT_SUMMARY_LANGUAGE,
    display_summary: bool = DEFAULT_DISPLAY_SUMMARY,
    cuda_retries: int = DEFAULT_CUDA_RETRIES,
    resume: bool = False,
    multilingual: bool = DEFAULT_MULTILINGUAL,
    keep_video: bool = False,
) -> None:
    """Transcribe a video/audio file, or a video URL, to <file>.txt and <file>.srt."""
    delete_override = _delete_video_override(delete_video, keep_video)
    _ensure_cuda_ld_library_path(resolve_device(model, device))

    from whisper_transcriber.cli import run_transcribe

    exit_code = run_transcribe(
        file=file,
        model=model,
        device=device,
        compute_type=compute_type,
        language=language,
        beam_size=beam_size,
        video_download_dir=video_download_dir,
        video_download_command=video_download_command,
        cookies_from_browser=cookies_from_browser,
        cookies=cookies,
        delete_video=delete_override,
        cpu_fallback=cpu_fallback,
        summarize=summarize,
        summary_model=summary_model,
        summary_api_key=summary_api_key,
        summary_base_url=summary_base_url,
        summary_prompt=summary_prompt,
        summary_language=summary_language,
        display_summary=display_summary,
        cuda_retries=cuda_retries,
        resume=resume,
        multilingual=multilingual,
    )
    raise SystemExit(exit_code)


@task(aliases=["summary"])
def summarize(
    c: Context,
    file: str,
    model: str = DEFAULT_SUMMARY_MODEL,
    api_key: str | None = None,
    base_url: str | None = None,
    prompt: str | None = None,
    output: str | None = None,
    language: str | None = DEFAULT_SUMMARY_LANGUAGE,
    display: bool = DEFAULT_DISPLAY_SUMMARY,
    display_summary: bool = DEFAULT_DISPLAY_SUMMARY,
    gemini: bool = True,
    gemini_api_key: str | None = None,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    transcription_model: str = DEFAULT_MODEL,
    device: str = DEFAULT_DEVICE,
    compute_type: str = DEFAULT_COMPUTE_TYPE,
    video_download_dir: str = DEFAULT_VIDEO_DOWNLOAD_DIR,
    video_download_command: str = DEFAULT_VIDEO_DOWNLOAD_COMMAND,
    cookies_from_browser: str | None = DEFAULT_COOKIES_FROM_BROWSER,
    cookies: str | None = DEFAULT_COOKIES_FILE,
    delete_video: bool = False,
    keep_video: bool = False,
    resume: bool = False,
) -> None:
    """Summarize a transcript or video URL (Gemini first, then local transcription)."""
    from whisper_transcriber.downloader import is_video_url

    delete_override = _delete_video_override(delete_video, keep_video)
    if is_video_url(file):
        _ensure_cuda_ld_library_path(resolve_device(transcription_model, device))

    from whisper_transcriber.cli import run_summarize

    exit_code = run_summarize(
        file=file,
        model=model,
        api_key=api_key,
        base_url=base_url,
        prompt=prompt,
        output=output,
        language=language,
        display=display and display_summary,
        gemini=gemini,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        transcription_model=transcription_model,
        device=device,
        compute_type=compute_type,
        video_download_dir=video_download_dir,
        video_download_command=video_download_command,
        cookies_from_browser=cookies_from_browser,
        cookies=cookies,
        delete_video=delete_override,
        resume=resume,
    )
    raise SystemExit(exit_code)


@task
def models(c: Context) -> None:
    """List transcription models; choose one with transcribe --model=NAME."""
    from faster_whisper.utils import available_models

    print("Model                 Backend          Automatic device")
    for name, spec in ONNX_MODELS.items():
        marker = " (default)" if name == DEFAULT_MODEL else ""
        print(f"{name:<21} ONNX Runtime     CPU/int8{marker}\n  {spec.description}")
    for name in available_models():
        marker = " (default)" if name == DEFAULT_MODEL else ""
        print(f"{name:<21} faster-whisper   CUDA/{DEFAULT_COMPUTE_TYPE}{marker}")
    print("\nChoose per run: uv run inv transcribe audio.mp4 --model=parakeet")
    print("Whisper also accepts CTranslate2 model directories and Hugging Face model IDs.")


@task
def diagnose(c: Context) -> None:
    """Print Python/GPU/CUDA/library diagnostics."""
    from whisper_transcriber.cli import run_diagnose

    raise SystemExit(run_diagnose())


@task
def cuda_env(c: Context) -> None:
    """Print a shell export command for LD_LIBRARY_PATH pointing at the
    project-local CUDA libraries, for use outside of `inv transcribe`.
    """
    lib_dirs = cuda_library_dirs()
    if not lib_dirs:
        print(
            "No bundled CUDA libraries found. Install them with:\n"
            "  uv add nvidia-cublas-cu12 nvidia-cudnn-cu12",
            file=sys.stderr,
        )
        raise SystemExit(1)
    print(f'export LD_LIBRARY_PATH="{":".join(lib_dirs)}:$LD_LIBRARY_PATH"')


@task
def env_sync(c: Context) -> None:
    """Copy missing .env.example variables to .env without overwriting values."""
    from whisper_transcriber.env_sync import sync_env

    try:
        added = sync_env()
    except OSError as exc:
        print(f"Error syncing environment configuration: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    except UnicodeError as exc:
        print("Error: Environment configuration files must be UTF-8.", file=sys.stderr)
        raise SystemExit(1) from exc
    if added:
        print(f"Added configuration variables to .env: {', '.join(added)}")
    else:
        print(".env is up to date.")


@task
def test(c: Context) -> None:
    """Run the test suite (no GPU or model download required)."""
    c.run("uv run pytest", pty=True)


@task
def lint(c: Context) -> None:
    """Run ruff checks and formatting checks."""
    c.run("uv run ruff check .", pty=True)
    c.run("uv run ruff format --check .", pty=True)

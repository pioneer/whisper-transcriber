# whisper-transcriber

Local, offline video/audio transcription powered by
[Fluid Speech Pro](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx)
and Parakeet via ONNX Runtime, or
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2).
No cloud APIs, no PyTorch dependency, no artificial duration limits — built
for long recordings (multi-hour) on a modest GPU (tested on a 4 GB GTX 1050
Ti Mobile).

## Features

- Transcribes `mp4`, `mkv`, `webm`, `mp3`, `wav`, `m4a` directly.
- Writes `<file>.txt` (human-readable, timestamped) and `<file>.srt`
  (standard subtitles) next to the source file.
- Streams segments as they are produced — never buffers the whole
  transcript in memory, so hours-long files are fine.
- Live progress: detected language, model/device, media position / total
  duration, percentage complete, real (wall-clock) time elapsed, and estimated
  transcription time remaining (based on the current attempt's speed).
- Voice activity detection (VAD) enabled by default.
- Joint multilingual recognition with Fluid/Parakeet. Whisper supports automatic
  language detection or explicit `--language=uk` / `--language=ru`.
- Clean Ctrl+C handling — partial output is kept; pass `--resume` on the next
  invocation to continue from the last completed segment.
- Prints CUDA initialization/library errors and falls back to CPU by default.
  If CUDA runs out of VRAM, it keeps resuming on CUDA while progress advances.
  If CUDA stalls, it allows two additional attempts without progress, then
  resumes on CPU. Configure `--cuda-retries` or disable CPU fallback with
  `--no-cpu-fallback`.
- `uv run inv diagnose` reports Python/OS/library/CUDA state without
  depending on PyTorch.

## Requirements

- Linux, Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- An NVIDIA GPU + driver, if you want to use CUDA (CPU also works, just
  slower)

## Installation

```bash
git clone <this-repo>
cd whisper-transcriber
uv sync
```

`uv sync` creates `.venv/` and installs everything from `pyproject.toml` /
`uv.lock`, including the CUDA 12 runtime libraries
(`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`) needed by CTranslate2 — you do
not need a system-wide CUDA toolkit install.

### Updating environment configuration

After pulling updates, run:

```bash
uv run inv env-sync
```

This appends variables newly listed in `.env.example` to `.env`, without changing
existing values, comments, or custom variables. Optional variables stay commented
out; uncomment them and supply real values when you want to enable them.
Both active and commented assignments count as existing variables, so repeated
runs do not add duplicates. Only variable names are printed, never values.
If `.env` does not exist, it is created as a copy of `.env.example`.
The command uses the files in the current working directory.

## Usage

```bash
# Basic transcription (Whisper large-v3, CUDA/int8_float32, auto language detection)
uv run inv transcribe path/to/video.mp4

# List available transcription models
uv run inv models

# Choose a model for this run only
uv run inv transcribe path/to/video.mp4 --model=parakeet
uv run inv transcribe path/to/video.mp4 --model=fluid-speech-pro
uv run inv transcribe path/to/video.mp4 --model=large-v3-turbo
uv run inv transcribe path/to/video.mp4 --model=large-v3

# Force Ukrainian or Russian with a Whisper model
uv run inv transcribe path/to/video.mp4 --model=large-v3-turbo --language=uk
uv run inv transcribe path/to/video.mp4 --model=large-v3-turbo --language=ru

# Use a smaller Whisper model
uv run inv transcribe path/to/video.mp4 --model=small

# Run on CPU (no GPU / CUDA not available)
uv run inv transcribe path/to/video.mp4 --device=cpu

# Transcribe and automatically generate an AI summary
uv run inv transcribe path/to/video.mp4 --summarize

# Transcribe and summarize using a specific AI model or local Ollama
uv run inv transcribe path/to/video.mp4 --summarize --summary-model=gpt-4o-mini
uv run inv transcribe path/to/video.mp4 --summarize --summary-base-url=http://localhost:11434/v1 --summary-model=llama3.2

# Stay on CUDA while progressing; allow two stalled retries before CPU fallback
uv run inv transcribe path/to/video.mp4 --cpu-fallback

# Allow four additional CUDA attempts without progress before switching to CPU
uv run inv transcribe path/to/video.mp4 --cuda-retries=4

# Switch to CPU on the first OOM without progress (still resume CUDA if progressing)
uv run inv transcribe path/to/video.mp4 --cuda-retries=0

# Fail when stalled retries are exhausted instead of switching to CPU
uv run inv transcribe path/to/video.mp4 --no-cpu-fallback

# Full override
uv run inv transcribe path/to/video.mp4 --model=small --device=cpu \
    --compute-type=int8 --language=uk --beam-size=1

# Diagnostics
uv run inv diagnose

# Tests
uv run inv test
```

This produces `video.txt` and `video.srt` next to `video.mp4`.

### Resuming after Ctrl-C

Run the same command with `--resume` to append to the saved TXT/SRT pair:

```bash
uv run inv transcribe path/to/video.mp4 --resume --summarize
uv run inv transcribe "https://youtu.be/ShWbeRj0QUk" --resume --summarize

# Keep retries on CUDA only, stopping if the stalled retry limit is exhausted
uv run inv transcribe path/to/video.mp4 --resume --cuda-retries=4 --no-cpu-fallback
```

Resume uses the last completed subtitle's millisecond end timestamp and preserves
subtitle numbering. Work interrupted within a segment is redone. Use the same
unchanged media and transcription settings; both output files must remain together.
For URLs, keep the same URL and download directory. No existing output starts a
fresh transcription; incomplete or mismatched files produce an error without being
overwritten. Without `--resume`, rerunning replaces the transcript as before.
Resumed Whisper transcription skips VAD, as with automatic OOM retries.
Fluid/Parakeet retain VAD when resuming and skip recognition of the completed prefix.

A restarted command uses its requested device (`auto` by default), even if the
previous process fell back to CPU. CUDA retries can recover transient memory
pressure, but cannot guarantee success if the model exceeds available VRAM.
The CUDA retry budget applies only to attempts without progress; each advancing
attempt resets it. `--no-cpu-fallback` keeps attempts on CUDA and fails only
after the stalled retry budget is exhausted.

### Transcribing from a video URL

Pass a URL instead of a local path, and the video is downloaded first with
[`yt-dlp`](https://github.com/yt-dlp/yt-dlp) (must be installed separately,
e.g. `pip install 'yt-dlp[default]'` or via your system package manager).
YouTube downloads also need a supported JavaScript runtime such as
[Deno](https://github.com/yt-dlp/yt-dlp/wiki/EJS) on `PATH`. FFmpeg is needed when
merging separate video/audio streams.

```bash
uv run inv transcribe https://example.com/watch?v=abc123

# Change the download folder (default: ~/Video)
uv run inv transcribe https://example.com/watch?v=abc123 --video-download-dir=/data/videos

# Keep the downloaded video once transcription finishes (default: deleted)
uv run inv transcribe https://example.com/watch?v=abc123 --keep-video

# Use a different download tool/command; {url} and {output} are substituted
uv run inv transcribe https://example.com/watch?v=abc123 \
    --video-download-command="yt-dlp --format best -o {output} {url}"

# Pass cookies if YouTube blocks with "Sign in to confirm you're not a bot"
uv run inv transcribe https://example.com/watch?v=abc123 --cookies-from-browser=firefox
# Or set in .env: YTDLP_COOKIES_FROM_BROWSER=firefox
```

If YouTube reports `a.addOnDisposeCallback is not a function`, followed by
`Only images are available` or `Requested format is not available`, update
yt-dlp through the package manager used to install it, then check the version
visible to the project:

```bash
uv run yt-dlp --version
```

This [upstream player bug](https://github.com/yt-dlp/yt-dlp/issues/18123) was fixed
in yt-dlp `2026.11.23`. For URL summaries, `--no-gemini` skips the Gemini request
and goes directly to local transcription if the API keeps timing out.

The TXT/SRT outputs are written next to the downloaded video file inside the
download folder, named after the video's title (e.g. `My Video.a1b2c3d4e5.mp4`,
with a short tag derived from the URL). Re-running the same URL reuses that
same destination path, so a finished download is skipped and an interrupted
one is resumed instead of starting over — and if transcription itself fails
(e.g. an out-of-memory error) or is interrupted, the downloaded video is kept,
so the next run doesn't need to re-download it. After successful transcription,
downloaded media is deleted by default; TXT/SRT and summaries remain.

Retention priority is **CLI flags > `DELETE_VIDEO` in `.env` > default (`true`)**.
Set `DELETE_VIDEO=false` to keep downloads by default. Use `--delete-video` to
override that setting, or `--keep-video` to keep a download for one run.
The flags are mutually exclusive. Boolean environment values accept
`true/false`, `yes/no`, `on/off`, or `1/0` (case-insensitive); invalid values
produce an error unless a CLI override is given. Local input files are never
deleted. If summarization fails after transcription succeeds, the download is
still deleted unless retention was requested; the transcript remains for retrying.

### TXT output format

```
[00:00:03 → 00:00:09] Вітаю всіх сьогодні...
[00:00:09 → 00:00:15] Сьогодні ми поговоримо...
```

### SRT output format

Standard SRT, with millisecond-precision timestamps:

```
1
00:00:03,000 --> 00:00:09,000
Вітаю всіх сьогодні...

2
00:00:09,000 --> 00:00:15,000
Сьогодні ми поговоримо...
```

### AI Summarization

Generate structured Markdown summaries (`<file>.summary.md`) from transcripts using any OpenAI-compatible API (OpenAI, local Ollama, Groq, OpenRouter, vLLM, etc.):

```bash
# Summarize an existing transcript (or media file with existing .txt/.srt)
uv run inv summarize path/to/video.txt
# Alternatively, use the 'summary' alias
uv run inv summary path/to/video.mp4

# Using OpenAI (set in .env file, shell environment, or pass --api-key)
# In .env: OPENAI_API_KEY=sk-...
# Or in shell: export OPENAI_API_KEY="sk-..."
uv run inv summarize path/to/video.txt --model=gpt-4o-mini

# Using local Ollama (auto-detected if running at http://localhost:11434 and no API key set)
uv run inv summarize path/to/video.txt --base-url=http://localhost:11434/v1 --model=llama3.2

# Custom output file path
uv run inv summarize path/to/video.txt --output=path/to/custom_summary.md

# Specify the summary language (e.g. English, Ukrainian, etc.)
uv run inv summarize path/to/video.txt --language=English
uv run inv summarize path/to/video.txt -l Ukrainian

# Summaries are displayed in the console with formatted Markdown by default;
# pass --no-display (or --no-display-summary) to only save to file
uv run inv summarize path/to/video.txt --no-display

# Make summary directly during transcription
uv run inv transcribe path/to/video.mp4 --summarize
uv run inv transcribe path/to/video.mp4 --summarize --summary-language=English
uv run inv transcribe path/to/video.mp4 --summarize --no-display-summary
```

For long recordings, multi-chunk map-reduce summarization is performed automatically to stay within LLM context windows.

### YouTube summary only

```bash
# Summary only: try Gemini directly from the URL first
uv run inv summary 'https://www.youtube.com/watch?v=VIDEO_ID'

# Transcript AND summary: always download and transcribe locally
uv run inv transcribe 'https://www.youtube.com/watch?v=VIDEO_ID' --summarize

# Summary language and output path work with either summary provider
uv run inv summary 'https://youtu.be/VIDEO_ID' --language=English --output=summary.md

# Skip Gemini, or customize the local transcription fallback
uv run inv summary 'https://youtu.be/VIDEO_ID' --no-gemini
uv run inv summary 'https://youtu.be/VIDEO_ID' --transcription-model=small --device=cpu

# Continue an interrupted local transcription, then summarize (skips Gemini)
uv run inv summary 'https://youtu.be/VIDEO_ID' --resume
```

Set `GEMINI_API_KEY` in your `.env` or shell to enable the direct route. Obtain a
Gemini Developer API key from [Google AI Studio](https://aistudio.google.com/apikey);
a Gemini app subscription alone does not supply API access. You can override
`GEMINI_MODEL` (default `gemini-3.8-flash`) or pass `--gemini-model`.
The transcript summarizer's `--model`, `--api-key`, and `--base-url` still configure
the existing OpenAI-compatible provider, not Gemini.

When Gemini succeeds, **no video is downloaded and no local transcription runs**.
Only a Markdown summary is written, by default to
`~/Video/youtube.<video-id>.summary.md` (or `--video-download-dir` / `--output`).
No request to YouTube is made to discover the video title on this route.
`summary` and `summarize` are aliases and behave identically.

If Gemini is temporarily overloaded (HTTP 503), the request is retried up to three
times over about 26 seconds. HTTP 403 usually means the video is not public, but it
can also mean the API key lacks permission.

If the Gemini key is absent, the video is inaccessible, or the API fails, the
command reports the reason and downloads/transcribes locally, then summarizes
the transcript with the existing provider. This fallback requires the usual
downloader, Whisper model, and transcript-summary provider configuration.
Its TXT/SRT intermediates are retained; the summary is saved next to them unless
`--output` is given. Download options, cookie authentication, `--keep-video`, and
`--delete-video` are available on the summary command too. Its downloaded media
is deleted by default, with the same CLI/environment precedence as transcription.
Existing local-file summary behavior is unchanged: it uses an existing TXT/SRT.

Gemini receives the public YouTube URL and summary instructions; local media,
transcripts, and browser cookies are not sent to Gemini. API usage may incur
charges and is subject to Google's quotas and data policies. According to the
[Gemini video documentation](https://ai.google.dev/gemini-api/docs/video-understanding),
only public videos are supported (not private or unlisted videos), and free-tier
YouTube input is limited to eight hours per day. Model summaries can be inaccurate;
check important claims against the source.

YouTube's in-page “Ask YouTube” AI is not used: there is no documented public API
for this feature, and the tool does not automate the YouTube or Gemini web UI.

## Transcription models

Run `uv run inv models` to list model names. Select one with
`uv run inv transcribe file.mp4 --model=NAME`; this does not change future runs.
URL summarization's local fallback uses the same default and accepts
`--transcription-model=NAME` (its `--model` selects the summarizer instead).

| Model | Backend / automatic device | Notes |
|-------|----------------------------|-------|
| `fluid-speech-pro` | ONNX Runtime, CPU/int8 | Optional; English, Russian, Ukrainian and 22 other languages |
| `parakeet` | ONNX Runtime, CPU/int8 | NVIDIA Parakeet TDT 0.6B v3; same 25 languages |
| `large-v3-turbo` | faster-whisper, CUDA/int8_float32 | Faster Whisper; some accuracy loss versus large-v3 |
| `large-v3` | faster-whisper, CUDA/int8_float32 | **Default.** Often exceeds 4 GB VRAM and falls back to CPU |
| `medium`, `small`, etc. | faster-whisper, CUDA/int8_float32 | Existing Whisper names, CT2 directories and Hugging Face IDs still work |

`--device=auto` chooses CPU for Fluid/Parakeet and CUDA for Whisper.
Fluid/Parakeet currently support CPU only, avoiding CUDA/cuDNN compatibility
problems on Pascal GPUs such as the GTX 1050 Ti. They accept
`--compute-type=int8` (default) or `--compute-type=float32`.
Whisper's compute types and CUDA-to-CPU fallback remain unchanged.

Fluid/Parakeet recognize languages jointly with greedy decoding.
`--language`, `--multilingual` and `--beam-size` apply only to Whisper and do not
alter ONNX decoding; the command prints a reminder when an ONNX model is selected.
These ONNX models do not report detected language or language confidence.
They use regular (not "clean mode") output, preserving fillers and repetitions
as recognized, and provide VAD-segment timestamps for TXT/SRT.
They process media in bounded 60-second audio windows with VAD; window boundaries
can affect words spanning a boundary. Resuming decodes and discards the completed
prefix without recognizing it again. Whole recordings are not buffered in memory.

In exploratory tests on the i7-8750H / GTX 1050 Ti laptop, Fluid CPU/int8 ran at
roughly 3–4 times real time and Parakeet CPU/int8 at 6–7 times real time.
These are not accuracy guarantees: no human-verified reference transcripts were
used, and mixed-language speech can still contain errors.

> **Compute type note:** `int8_float16` is only efficient on GPUs with
> compute capability ≥ 7.0 (Turing and newer). Pascal-generation cards
> like the GTX 1050 Ti (compute capability 6.1) don't support it
> efficiently, so the Whisper default is `int8_float32`, which CTranslate2
> confirms is supported (`uv run inv diagnose` lists supported compute
> types per device). If you have a newer GPU, override with
> `--compute-type=int8_float16` for extra speed.

If you hit out-of-memory errors with `medium`, try:

```bash
uv run inv transcribe file.mp4 --model=small
# or
uv run inv transcribe file.mp4 --compute-type=int8
```

### Keeping `large-v3` quality despite VRAM limits

VRAM usage isn't fixed for the whole run — it can grow during decoding, so
an OOM can happen partway through a long file even if the model loaded
fine. By default this resumes on CPU automatically when that happens (see
above), so you don't need to do anything. If you want to avoid the CPU
slowdown and stay on GPU, try, in order:

```bash
# Lightest CUDA compute type (uses less VRAM than the default int8_float32)
uv run inv transcribe file.mp4 --model=large-v3 --compute-type=int8

# Greedy decoding uses less memory than beam search, at a small accuracy cost
uv run inv transcribe file.mp4 --model=large-v3 --compute-type=int8 --beam-size=1

# No VRAM limit at all (uses system RAM instead), just slower
uv run inv transcribe file.mp4 --model=large-v3 --device=cpu
```

Also close other GPU-using programs before starting a long transcription.

## How models are downloaded/cached

The first time you use a Whisper model name, `faster-whisper` downloads it
from the Hugging Face Hub and caches it under `~/.cache/huggingface/`
(controlled by the standard `HF_HOME` / `HUGGINGFACE_HUB_CACHE`
environment variables). Subsequent runs reuse the cached copy — no
network access is needed afterwards. There is no cloud transcription API
involved; only the model *weights* are downloaded once, all inference
runs locally.

Fluid/Parakeet download only the selected precision's ONNX weights into
`~/.cache/whisper-transcriber/<model>/` (or
`$XDG_CACHE_HOME/whisper-transcriber/<model>/`). Their Silero VAD model uses
the standard Hugging Face cache. Once both are cached, they work offline
(including with `HF_HUB_OFFLINE=1`). No media or transcripts leave the machine.
Both ONNX models use the CC BY 4.0 license; see the
[Fluid model card](https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx)
and [Parakeet model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3).

## CUDA troubleshooting (Linux)

Modern `faster-whisper` / CTranslate2 builds link against CUDA 12
libraries (cuBLAS, cuDNN 9) at the *shared library* level, independent of
what your NVIDIA driver reports as the max supported CUDA version. This
project depends on the `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` PyPI
wheels so you don't need a system CUDA toolkit — but the dynamic linker
still needs to find those `.so` files via `LD_LIBRARY_PATH`.

`uv run inv transcribe ...` handles this automatically: it detects the
CUDA libraries bundled in `.venv` and re-executes itself with
`LD_LIBRARY_PATH` set correctly before importing faster-whisper, so you
normally don't have to do anything.

If you want to run something else (a script, a Python REPL, `python -m
whisper_transcriber...`) against the same libraries, print the required
export with:

```bash
uv run inv cuda-env
# prints, e.g.:
# export LD_LIBRARY_PATH=".../whisper-transcriber/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:.../nvidia/cudnn/lib:$LD_LIBRARY_PATH"
```

Then evaluate it in your shell:

```bash
eval "$(uv run inv cuda-env)"
```

**Common CUDA problems and fixes:**

- **`libcudnn.so.9: cannot open shared object file`** or similar for
  `libcublas` — `LD_LIBRARY_PATH` isn't set. Use `uv run inv transcribe`
  (handles it automatically) or `eval "$(uv run inv cuda-env)"` first.
- **`CUDA driver version is insufficient`** / no CUDA device found — your
  NVIDIA driver is missing, too old, or the GPU isn't visible (check
  `nvidia-smi`). Run `uv run inv diagnose` for details. As a workaround,
  pass `--device=cpu`.
- **Out of memory / `CUDA_ERROR_OUT_OF_MEMORY`** — close other
  GPU-hungry programs, use a smaller `--model` (e.g. `small`), or a
  lighter `--compute-type` (e.g. `int8`).
- **Model download failures** — check your internet connection; once a
  model is cached under `~/.cache/huggingface/`, no network is required.

When CUDA cannot initialize (including `CUDA failed with error unknown error`)
or required CUDA libraries are missing, the tool prints the original error and
continues on CPU by default, keeping the same model. Use `--no-cpu-fallback`
with `inv transcribe` to fail instead. GPU-only compute types switch to `int8`
for CPU fallback. Check `nvidia-smi` and `uv run inv diagnose` to investigate
the driver; CPU fallback does not repair the driver itself. To bypass CUDA for
a summary, use `uv run inv summary URL --device=cpu --compute-type=int8`.

For VRAM exhaustion at model load or mid-transcription,
it keeps resuming on CUDA whenever the saved media position advances, resetting
the stalled retry counter. If an attempt makes no progress, it allows up to
`--cuda-retries` additional attempts (default: 2) at that position. The previous
iterator is released and garbage collected before retrying. Progress-making
OOMs do not consume the budget, even with `--cuda-retries=0`.
After stalled retry exhaustion, `--cpu-fallback` (enabled by default) resumes on CPU;
`--no-cpu-fallback` fails instead. Each attempt resumes from the last completed
segment, preserving existing output and the same model/quality.

The progress line includes approximate transcription time remaining. It uses
media progress and wall time from the current attempt, resetting after retries
or a device switch. Unknown duration or no progress shows `remaining unknown`.
The estimate excludes subsequent AI summarization and can fluctuate with silence
or varying speech density.

## Project layout

```
whisper-transcriber/
├── pyproject.toml
├── uv.lock
├── tasks.py                     # Invoke tasks (CLI entry points)
├── README.md
├── src/
│   └── whisper_transcriber/
│       ├── __init__.py
│       ├── config.py            # centralized defaults
│       ├── transcriber.py       # faster-whisper integration
│       ├── onnx_backend.py      # streaming CPU ONNX integration
│       ├── models.py            # model names and backend/device selection
│       ├── downloader.py        # video URL download (yt-dlp)
│       ├── output.py            # TXT/SRT formatting + incremental writer
│       ├── cli.py               # orchestration, progress printing, errors
│       └── diagnostics.py       # environment/CUDA diagnostics
└── tests/
    ├── test_cli.py
    ├── test_downloader.py
    ├── test_output.py
    ├── test_timestamps.py
    └── test_transcriber.py
```

## Configuration defaults

Centralized in `src/whisper_transcriber/config.py`:

```python
model = "large-v3"
device = "auto"  # CPU for ONNX; CUDA for Whisper
compute_type = "int8_float32"  # Whisper; ONNX defaults to int8
beam_size = 5
vad_filter = True
language = None  # automatic detection
video_download_dir = "~/Video"
video_download_command = "yt-dlp -o {output} {url}"
delete_video = True
cpu_fallback = True
cuda_retries = 2
```

Override any of these per-run via CLI flags (see Usage above).

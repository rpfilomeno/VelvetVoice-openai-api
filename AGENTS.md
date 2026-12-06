# AGENTS.md

OpenAI-compatible TTS API (`POST /v1/audio/speech`, voice cloning, SSE streaming) wrapping
[VelvetVoice](https://github.com/ysharma3501/VelvetVoice). FastAPI + uvicorn, one process.

## Environment

- **Python 3.12 only** — the `miocodec` dependency requires `>=3.12,<3.13`; `uv sync --python 3.12`.
- **Never `uv run`** in this checkout once torch is installed by hand: `uv run` re-syncs first and
  re-downloads the 2.6 GB CUDA wheel. Use `.venv\Scripts\python.exe -m <module>` instead.
- Device/quality come from `VELVET_*` env vars (`app/config.py` is the source of truth; README has
  the table). Defaults target a 4 GB GPU.
- Weights land in `./velvet_models` (~1-2 GB, first load only); `voices/*.wav` are cloned references
  and are gitignored — `voices/Jelai.wav` is the local test clone.

## Commands

```powershell
.venv\Scripts\python.exe -m pytest -q                       # all 12 tests, no model/GPU needed
.venv\Scripts\python.exe -m pytest tests/test_api.py -q -k sse
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000    # single worker, always
.venv\Scripts\python.exe scripts\smoke.py http://127.0.0.1:8000 Jelai   # real model, buffered + SSE
```

Tests stub the model (`FakeEngine` in `tests/test_api.py`); keep it that way — no test may load
weights. ffmpeg-dependent tests skip themselves when `ffmpeg` is absent.

## Architecture

- `app/main.py` — routes, request schema, SSE event shaping. `create_app(settings, engine)` takes an
  injected engine, which is what tests use.
- `app/engine.py` — `VelvetEngine`: lazy load, one lock around every generation, voice-state cache.
- `app/audio.py` — PCM16/WAV encoding and ffmpeg transcoding. `app/voices.py` — clone registry.
- Streaming uses VelvetVoice's batch-one decoder: **24 kHz, no 48 kHz enhancer**, only `wav`/`pcm` at
  `speed == 1.0`; everything else is synthesized then sent as one body/delta. Buffered output is 48 kHz.

## Traps (each one already cost a debugging session)

- `tts.batch_size = 1` after load is deliberate: `VelvetTTS.stream()` refuses any other value, while
  `generate()` receives the configured batch size explicitly. Don't "restore" `settings.batch_size`.
- Voice switching assigns `tts.voice` and clears `tts._runtimes`: CUDA graphs bake in the voice
  prefix. Go through `VelvetEngine._select_voice`, never reset only one of the two.
- WAV is wrapped in-process (`wav_from_pcm16`), not by ffmpeg's muxer: a pipe is unseekable and ffmpeg
  writes an unknown data length. Same reason `wav_stream_header` uses `0xFFFFFFFF` sizes.
- `VELVET_LOAD_MODE=all` crashes on this CPU (llama.cpp wheel, `Windows Error 0xc000001d`).
  `_load()` falls back to `tts` mode and logs a warning; `/health.load_mode` shows what actually
  loaded, and `normalize: true` then answers 400. This is expected behaviour, not a regression.
- On this machine, quoting JSON through `curl.exe` in PowerShell produces a 422. Use
  `.venv\Scripts\python.exe` with `urllib` (or `scripts/smoke.py`) to hit the API.
- Flaky network: `uv sync` is not resumable. `uv sync --no-install-package torch`, then fetch the
  wheel with `aria2c -x16 --user-agent=curl/8.23.0` (mirrors 403 aria2's own UA) or
  `scripts/get-wheel.ps1`, verify the sha256 from `uv.lock`, `uv pip install --no-deps` it.
- Preset voice names are hardcoded in `app/voices.py` and mirror VelvetVoice's
  `information/characters.txt`; cloning a preset name is rejected by design.

## Conventions

- Requests are serialized by one lock — a slow SSE consumer delays other requests. Don't add
  concurrency without a producer/queue design.
- Errors from the engine/encoding surface as HTTP 400 with the library's message; don't invent
  custom error codes for the OpenAI surface.
- Keep `README.md` the user-facing doc; add operational detail there rather than here.

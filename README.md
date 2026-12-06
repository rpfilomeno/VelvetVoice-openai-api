# VelvetVoice OpenAI API

OpenAI-compatible text-to-speech server built on [VelvetVoice](https://github.com/ysharma3501/VelvetVoice).
Drop-in `/v1/audio/speech` endpoint, CPU or GPU, plus voice cloning through a small voice library.

## Requirements

- Python 3.12 (VelvetVoice's codec dependency requires it)
- [uv](https://docs.astral.sh/uv/)
- NVIDIA GPU + recent driver for CUDA (optional, CPU works)
- `ffmpeg` on `PATH` for `mp3`/`opus`/`aac`/`flac`, or for any `speed != 1.0` (`wav`/`pcm` at 1.0 need nothing)

## Install

```bash
uv sync
```

The first run downloads the VelvetVoice weights into `./velvet_models` (~500 MB) from Hugging Face.

### Flaky or slow connection

`uv sync` does not resume a dropped download, and the PyTorch CUDA wheel is ~2.6 GB. Fetch it
alongside the others, then install it by hand:

```powershell
# 1. everything except torch (never retries the big download)
uv sync --no-install-package torch

# 2. the wheel: URL and sha256 are the `torch-2.11.0+cu128...win_amd64` entry in uv.lock.
#    aria2 with 16 connections is 5-10x faster than one stream, but some mirrors 403 the
#    aria2 user agent - pass a browser/curl UA.
aria2c "<mirror>/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl" -d wheels -x16 -s16 -k4M `
  --user-agent=curl/8.23.0 --continue=true --max-tries=0 --retry-wait=5 `
  --checksum=sha-256=<sha256-from-uv.lock>
#    or the resumable single-stream fallback (no aria2):
./scripts/get-wheel.ps1 -Url "<mirror>" -ExpectedSha256 <sha256-from-uv.lock>

uv pip install --no-deps "wheels/torch-2.11.0+cu128-cp312-cp312-win_amd64.whl"
```

Run with the venv's interpreter, not `uv run`: `uv run` re-syncs first and will try to download
torch again.

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Mixing hosts is fine: any PyTorch index mirror serves the identical file, and the hash check
catches a bad one.

## Run

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Keep it at **one worker**: the model holds the GPU and requests are serialized internally.

If torch was installed by hand (the flaky-network path above), `uv run` re-syncs first and retries
that 2.6 GB download; start through the venv instead:

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

### Endpoints

| Route | Purpose |
| --- | --- |
| `POST /v1/audio/speech` | synthesis, buffered or streaming |
| `GET /v1/audio/voices` | presets + uploaded clones |
| `POST /v1/audio/voices` | upload a clone (`file`, optional `name`) |
| `DELETE /v1/audio/voices/{name}` | remove a clone |
| `GET /v1/models` | the single `velvetvoice` model |
| `GET /health` | load state, device, the `load_mode` that actually loaded, clone count |

## Docker

Published image: `rpfilomeno/velvetvoice-openai-api:latest`.

```bash
docker compose up -d            # pulls the published image (builds it if absent)
docker compose logs -f          # first start downloads the weights, ~500 MB
docker compose up -d --build    # rebuild from source after code changes
```

- `./velvet_models` and `./voices` are bind-mounted, so clones made on the host work inside the
  container and both survive rebuilds.
- GPU access comes from the `deploy.resources` block and needs Docker with the NVIDIA container
  toolkit (Docker Desktop on Windows uses the WSL2 GPU backend). For CPU-only hosting, set
  `VELVET_DEVICE=cpu` in `.env` and delete that block.
- `VELVET_API_KEY`, `VELVET_CODEC`, `VELVET_BATCH_SIZE`, `VELVET_PORT`, … are read from `.env`
  (copy `.env.example`).
- The image ships the Linux llama.cpp normalizer, so `VELVET_LOAD_MODE=all` really works there:
  `/health` reports `"load_mode": "all"` and `normalize: true` succeeds, unlike the Windows venv
  where that wheel crashes.
- Verified end to end on a 4 GB RTX 3050: container `Up (healthy)`, GPU `cuda:0`, buffered speech
  at 5.8x realtime once warm (1.5x on the first request), streaming at 266 ms to first audio.
- The image is ~19 GB on disk; the first build downloads ~7 GB (CUDA runtime base, torch, and the
  Linux CUDA runtime wheels). Expect over an hour on a slow link; rebuilds reuse the dependency layer
  unless `pyproject.toml`/`uv.lock` change.
- Interrupted builds resume: rerun `docker compose build` — completed layers and cached wheels are
  kept, only the interrupted file is fetched again. On a flaky link use `./scripts/docker-build.ps1`,
  which retries the build until the download layer completes (the Dockerfile already serializes uv
  downloads with `UV_CONCURRENT_DOWNLOADS=1` and a 10-minute timeout, because parallel streams are
  what reset).
- The container always runs `--workers 1`; scale by running more containers, not more workers.

## Usage

On Windows PowerShell, `curl.exe` mangles the inline JSON below and the server answers 422. Put the
body in a file and send `--data-binary @body.json`, or use the Python examples.

### Speech

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"velvetvoice","input":"Hello from VelvetVoice.","voice":"anna","response_format":"mp3"}' \
  --output hello.mp3
```

OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
speech = client.audio.speech.create(
    model="velvetvoice", voice="anna", input="Hello from VelvetVoice.", response_format="wav"
)
speech.write_to_file("hello.wav")
```

`model` is ignored (any value works). Supported `response_format`: `mp3` (default), `opus`, `aac`, `flac`, `wav`, `pcm`.
`speed` (0.25-4.0) is applied with ffmpeg's `atempo`, so pitch is preserved.

Two extras beyond the OpenAI schema: `normalize` (VelvetVoice neural text normalization for
math/symbols/dates — needs `VELVET_LOAD_MODE=all`) and `seed` (default 101).

### Streaming

`"stream_format": "sse"` follows the OpenAI speech stream: `speech.audio.delta` events carrying
base64 audio chunks, then `speech.audio.done` with token usage.

```bash
curl -N -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Long text streams while it is still being generated.","voice":"anna","response_format":"pcm","stream_format":"sse"}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
with client.audio.speech.with_streaming_response.create(
    model="velvetvoice", voice="anna", input="...", response_format="pcm", stream_format="sse"
) as response:
    for chunk in response.iter_bytes():
        ...  # raw SSE text: split on blank lines, parse the `data:` JSON events
```

For plain progressive audio (no SSE framing), send `"stream": true` with `response_format` `wav`
or `pcm`:

```bash
curl -N -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"Progressive WAV.","voice":"anna","response_format":"wav","stream":true}' \
  --output stream.wav
```

Limits of streaming: audio comes from VelvetVoice's batch-one incremental decoder, so it is
**24 kHz** (the 48 kHz enhancer needs the whole clip), only `wav`/`pcm` at `speed: 1.0` stream
progressively, and other combinations are synthesized first and sent as a single delta/body.
A slow client holds the GPU until its stream drains.


### Voice cloning

Upload a WAV reference (3-10 seconds, 1 second minimum, mono or stereo), then use its name anywhere a voice goes:

```bash
curl -X POST http://localhost:8000/v1/audio/voices \
  -F "file=@reference.wav" \
  -F "name=narrator"
```

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input":"This is my cloned voice.","voice":"narrator","response_format":"wav"}' \
  --output clone.wav
```

```bash
curl http://localhost:8000/v1/audio/voices           # list presets + clones
curl -X DELETE http://localhost:8000/v1/audio/voices/narrator
```

References are stored as `voices/<name>.wav` and truncated to 30 s when encoded.
Without `name`, the server assigns a random id. Dropping a WAV into `voices/` directly
registers it the same way (the file name becomes the voice id).

### Preset voices

`alba`, `anna`, `azelma`, `bill_boerst`, `caro_davy`, `charles`, `cosette`, `daan`, `eponine`,
`estelle`, `eve`, `fantine`, `george`, `giovanni`, `jane`, `javert`, `jean`, `juergen`, `lola`,
`marius`, `mary`, `michael`, `paul`, `peter_yearsley`, `rafael`, `stuart_bell`, `vera`.

## Configuration

All settings are environment variables.

| Variable | Default | Meaning |
| --- | --- | --- |
| `VELVET_DEVICE` | `auto` | `cuda`, `cuda:0`, `cpu` |
| `VELVET_BUNDLE` | `small` | `small` (better) or `mini` (low-end) |
| `VELVET_CODEC` | `48k` | `48k` (full quality) or `24k` (faster, lighter) |
| `VELVET_BATCH_SIZE` | `4` | Text chunks synthesized per batch; raise it on a big GPU, lower it if you run out of VRAM |
| `VELVET_FLOW_GAIN` | `1.1` | Voice expressiveness, 0.8-1.2 |
| `VELVET_LOAD_MODE` | `all` | `all`, `tts`, `normalizer`, `voice_gen`; `tts` saves RAM and drops `normalize` |
| `VELVET_CACHE_DIR` | `./velvet_models` | Weight cache |
| `VELVET_WARMUP` | `1` | Pre-run a batch at startup so the first request is fast (CUDA) |
| `VELVET_LOAD_ON_STARTUP` | `1` | Load weights during startup instead of on the first request |
| `VELVET_API_KEY` | *(empty)* | When set, require `Authorization: Bearer <key>` on `/v1/*` |
| `VELVET_VOICES_DIR` | `voices` | Where cloned reference WAVs live |
| `VELVET_MAX_INPUT_CHARS` | `4096` | Reject longer `input` |
| `VELVET_MAX_UPLOAD_MB` | `20` | Upload size cap |
| `FFMPEG_BINARY` | `ffmpeg` | ffmpeg executable |

## GPU notes

- The default PyTorch index is CUDA 12.8 (`pyproject.toml`). For another CUDA version, change the
  `pytorch-cu128` index URL, then run `uv sync`.
- Measured on an RTX 3050 Laptop (4 GB, `small`, 48 kHz), native venv with `VELVET_LOAD_MODE=tts`:
  ~2.7 GB VRAM in use, buffered speech at 6.9x realtime once warm (1.9x on the very first request),
  streamed speech at ~250 ms to first audio and 2.7x realtime. The Docker image (which loads the
  normalizer too) is slightly slower: 5.8x warm buffered, 266 ms to first streamed audio.
- On 4 GB cards, `VELVET_CODEC=24k` and `VELVET_BATCH_SIZE=4` are the safe combination; the `small`
  bundle plus 48 kHz enhancement fits, but leaves little headroom for batching.
- If the optional llama.cpp normalizer cannot load (its Windows wheel can require a newer CPU
  instruction set — seen as `Windows Error 0xc000001d`), the server logs a warning and continues in
  `tts` mode; `normalize: true` then answers 400 until `VELVET_LOAD_MODE` is changed and the wheel
  works. The Linux wheel in the Docker image loads fine.
- Voice states are cached in memory, and CUDA graphs are only rebuilt when the voice changes, so
  repeated requests on one voice are the fast path.

## Limitations

- Streamed audio is 24 kHz; buffered audio uses the configured `VELVET_CODEC` (48 kHz default).
- One process, one GPU, requests handled one at a time. Scale out with more servers, not workers.
- Cloned voices are single references; multi-sample cloning is not exposed by VelvetVoice.

## Tests

```bash
uv run pytest
```

With a hand-installed torch, swap in the venv interpreter for every command in this section:
`.venv\Scripts\python.exe -m pytest`, `.venv\Scripts\python.exe scripts\smoke.py`.

The route tests stub the model out, so they need no weights, GPU, or ffmpeg (the ffmpeg test is skipped
when it is missing).

End-to-end check against a running server (real model, cloned voice, buffered + SSE):

```bash
uv run python scripts/smoke.py            # http://127.0.0.1:8000, voice "Jelai"
uv run python scripts/smoke.py http://host:8000 anna
```

It writes `smoke_jelai.wav` and fails on silence, short audio, or a broken stream.

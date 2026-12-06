"""OpenAI-compatible /v1/audio/speech server backed by VelvetVoice."""

import base64
import json
import secrets
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from .audio import MEDIA_TYPES, AudioEncodingError, encode, to_pcm16, wav_stream_header
from .config import Settings
from .voices import PRESET_VOICES, VoiceError, VoiceStore


class SpeechRequest(BaseModel):
    model: str = "velvetvoice"
    input: str
    voice: str = "alba"
    response_format: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] = "mp3"
    speed: float = Field(1.0, ge=0.25, le=4.0)
    # "sse" streams speech.audio.delta events (OpenAI); `stream` is an extension that sends
    # the same 24 kHz audio as chunked binary, for clients that can play a progressive body.
    stream_format: Literal["audio", "sse"] = "audio"
    stream: bool = False
    # VelvetVoice extras
    normalize: bool = False
    seed: int = 101


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, separators=(',', ':'))}\n\n"


def _usage(text: str, samples: int, sample_rate: int) -> dict:
    # shortcut: approximate token counts (4 chars/token in, one token per 20 ms of audio out).
    input_tokens = max(1, len(text) // 4)
    output_tokens = max(1, samples // (sample_rate // 50))
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def create_app(settings: Settings | None = None, engine=None) -> FastAPI:
    settings = settings or Settings.from_env()
    store = VoiceStore(settings.voices_dir, settings.max_upload_mb * 1024 * 1024)
    if engine is None:
        from .engine import VelvetEngine

        engine = VelvetEngine(settings, store)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if settings.load_on_startup:
            engine.load()
        yield

    app = FastAPI(title="VelvetVoice OpenAI TTS", version="0.1.0", lifespan=lifespan)

    def auth(authorization: str | None = Header(default=None)) -> None:
        if not settings.api_key:
            return
        token = (authorization or "").removeprefix("Bearer ").strip()
        if not secrets.compare_digest(token, settings.api_key):
            raise HTTPException(
                status_code=401,
                detail="Invalid API key.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def require_voice(name: str) -> None:
        if store.path(name) is None and name not in PRESET_VOICES:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown voice '{name}'. Use a preset voice or upload a clone.",
            )

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "loaded": engine.loaded,
            "device": engine.device,
            "bundle": settings.bundle,
            "codec": settings.codec,
            "load_mode": engine.load_mode,
            "load_seconds": engine.load_seconds,
            "cloned_voices": len(store.names()),
        }

    @app.get("/v1/models", dependencies=[Depends(auth)])
    def models() -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": "velvetvoice",
                    "object": "model",
                    "created": 0,
                    "owned_by": "velvetvoice",
                }
            ],
        }

    @app.post("/v1/audio/speech", dependencies=[Depends(auth)])
    def speech(request: SpeechRequest) -> Response:
        text = request.input.strip()
        if not text:
            raise HTTPException(status_code=400, detail="input must not be empty.")
        if len(text) > settings.max_input_chars:
            raise HTTPException(
                status_code=400,
                detail=f"input exceeds {settings.max_input_chars} characters.",
            )
        require_voice(request.voice)

        fmt = request.response_format
        # Progressive audio is native 24 kHz without the 48 kHz enhancer, so only offer it
        # where the bytes are self-describing and no full-clip filter is needed.
        progressive = (
            (request.stream or request.stream_format == "sse")
            and fmt in ("wav", "pcm")
            and request.speed == 1.0
        )

        if request.stream_format == "sse":
            engine.load()  # surface load errors before the response starts

            def event_stream() -> Iterator[str]:
                samples, rate = 0, 24000
                try:
                    if progressive:
                        rate = engine.stream_sample_rate
                        first = True
                        for chunk in engine.stream(
                            text, request.voice, request.normalize, request.seed
                        ):
                            samples += len(chunk)
                            data = to_pcm16(chunk)
                            if fmt == "wav" and first:
                                data = wav_stream_header(rate) + data
                            first = False
                            yield _sse(
                                {
                                    "type": "speech.audio.delta",
                                    "audio": base64.b64encode(data).decode(),
                                }
                            )
                    else:
                        audio, rate = engine.synthesize(
                            text, request.voice, request.normalize, request.seed
                        )
                        samples = len(audio)
                        payload = encode(audio, rate, fmt, request.speed, settings.ffmpeg)
                        yield _sse(
                            {
                                "type": "speech.audio.delta",
                                "audio": base64.b64encode(payload).decode(),
                            }
                        )
                except (ValueError, RuntimeError) as error:
                    yield _sse(
                        {
                            "type": "error",
                            "error": {"type": "invalid_request_error", "message": str(error)},
                        }
                    )
                    return
                yield _sse({"type": "speech.audio.done", "usage": _usage(text, samples, rate)})

            headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
            if progressive:
                headers["X-Sample-Rate"] = str(engine.stream_sample_rate)
            return StreamingResponse(
                event_stream(), media_type="text/event-stream", headers=headers
            )

        if progressive and request.stream:
            engine.load()
            rate = engine.stream_sample_rate

            def audio_stream() -> Iterator[bytes]:
                if fmt == "wav":
                    yield wav_stream_header(rate)
                for chunk in engine.stream(
                    text, request.voice, request.normalize, request.seed
                ):
                    yield to_pcm16(chunk)

            return StreamingResponse(
                audio_stream(),
                media_type=MEDIA_TYPES[fmt],
                headers={"Cache-Control": "no-store", "X-Sample-Rate": str(rate)},
            )

        started = time.perf_counter()
        try:
            samples, sample_rate = engine.synthesize(
                text, request.voice, request.normalize, request.seed
            )
            payload = encode(samples, sample_rate, fmt, request.speed, settings.ffmpeg)
        except (AudioEncodingError, ValueError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=500, detail=str(error)) from error
        return Response(
            payload,
            media_type=MEDIA_TYPES[fmt],
            headers={
                "X-Generation-Seconds": f"{time.perf_counter() - started:.3f}",
                "X-Sample-Rate": str(sample_rate),
            },
        )

    @app.get("/v1/audio/voices", dependencies=[Depends(auth)])
    def list_voices() -> dict:
        data = [
            {"id": name, "object": "voice", "type": "clone"} for name in store.names()
        ] + [{"id": name, "object": "voice", "type": "preset"} for name in PRESET_VOICES]
        return {"object": "list", "data": data}

    @app.post("/v1/audio/voices", status_code=201, dependencies=[Depends(auth)])
    def upload_voice(file: UploadFile = File(...), name: str | None = Form(default=None)) -> dict:
        limit = settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        try:
            voice = store.add(name, data)
        except VoiceError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        return {"id": voice, "object": "voice", "type": "clone"}

    @app.delete("/v1/audio/voices/{name}", dependencies=[Depends(auth)])
    def delete_voice(name: str) -> dict:
        if not store.delete(name):
            raise HTTPException(status_code=404, detail=f"Voice '{name}' not found.")
        engine.forget_voice(name)
        return {"id": name, "object": "voice", "deleted": True}

    return app


app = create_app()

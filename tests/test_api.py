"""Route and voice-registry tests; the model is replaced by a deterministic stub."""

import base64
import io
import json
import shutil
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


class FakeEngine:
    loaded = True
    device = "cpu"
    load_seconds = 0.0
    stream_sample_rate = 24000
    load_mode = "tts"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def load(self) -> None:
        pass

    def synthesize(self, text, voice, normalize=False, seed=101):
        self.calls.append({"text": text, "voice": voice, "normalize": normalize, "seed": seed})
        return np.full(48000, 0.25, dtype=np.float32), 48000

    def stream(self, text, voice, normalize=False, seed=101, chunk_frames=4):
        self.calls.append({"text": text, "voice": voice, "stream": True})
        yield np.full(2400, 0.25, dtype=np.float32)
        yield np.full(2400, 0.25, dtype=np.float32)

    def forget_voice(self, name: str) -> None:
        pass


def make_client(tmp_path, **overrides):
    settings = Settings(voices_dir=tmp_path / "voices", load_on_startup=False, **overrides)
    engine = FakeEngine()
    return TestClient(create_app(settings, engine)), engine


def wav_bytes(seconds=3.0, rate=24000):
    samples = (np.sin(np.linspace(0, 100, int(rate * seconds))) * 8000).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return buffer.getvalue()


def test_preset_voice_returns_wav(tmp_path):
    client, engine = make_client(tmp_path)
    response = client.post(
        "/v1/audio/speech",
        json={"input": "Hello there.", "voice": "anna", "response_format": "wav"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content[:4] == b"RIFF"
    assert engine.calls[0]["voice"] == "anna"
    with wave.open(io.BytesIO(response.content)) as wav:
        assert wav.getframerate() == 48000
        assert wav.getnframes() == 48000


def test_pcm_is_raw_16_bit(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.post(
        "/v1/audio/speech",
        json={"input": "Hi.", "voice": "alba", "response_format": "pcm"},
    )
    assert response.status_code == 200
    assert len(response.content) == 48000 * 2


def test_unknown_voice_rejected_without_model_call(tmp_path):
    client, engine = make_client(tmp_path)
    response = client.post(
        "/v1/audio/speech", json={"input": "Hi.", "voice": "../../etc/passwd"}
    )
    assert response.status_code == 400
    assert engine.calls == []


def test_empty_input_rejected(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.post("/v1/audio/speech", json={"input": "   ", "voice": "alba"})
    assert response.status_code == 400


def test_upload_then_clone_voice_is_used(tmp_path):
    client, engine = make_client(tmp_path)
    upload = client.post(
        "/v1/audio/voices",
        files={"file": ("ref.wav", wav_bytes(), "audio/wav")},
        data={"name": "narrator"},
    )
    assert upload.status_code == 201
    assert upload.json()["id"] == "narrator"

    listed = client.get("/v1/audio/voices").json()
    assert "narrator" in {voice["id"] for voice in listed["data"]}

    response = client.post(
        "/v1/audio/speech", json={"input": "Cloned.", "voice": "narrator"}
    )
    assert response.status_code == 200
    assert engine.calls[-1]["voice"] == "narrator"

    deleted = client.delete("/v1/audio/voices/narrator")
    assert deleted.status_code == 200
    assert client.delete("/v1/audio/voices/narrator").status_code == 404


def test_upload_rejects_bad_audio_and_preset_names(tmp_path):
    client, _ = make_client(tmp_path)
    not_wav = client.post(
        "/v1/audio/voices", files={"file": ("x.wav", b"not a wav", "audio/wav")}
    )
    assert not_wav.status_code == 400
    preset = client.post(
        "/v1/audio/voices",
        files={"file": ("x.wav", wav_bytes(), "audio/wav")},
        data={"name": "anna"},
    )
    assert preset.status_code == 400


def test_api_key_gate(tmp_path):
    client, _ = make_client(tmp_path, api_key="secret")
    body = {"input": "Hi.", "voice": "alba", "response_format": "wav"}
    assert client.post("/v1/audio/speech", json=body).status_code == 401
    ok = client.post(
        "/v1/audio/speech", json=body, headers={"Authorization": "Bearer secret"}
    )
    assert ok.status_code == 200
    assert client.get("/health").status_code == 200


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_speed_and_mp3_go_through_ffmpeg(tmp_path):
    client, _ = make_client(tmp_path)
    faster = client.post(
        "/v1/audio/speech",
        json={"input": "Hi.", "voice": "alba", "response_format": "wav", "speed": 2.0},
    )
    assert faster.status_code == 200
    with wave.open(io.BytesIO(faster.content)) as wav:
        assert 23500 <= wav.getnframes() <= 25500

    mp3 = client.post(
        "/v1/audio/speech", json={"input": "Hi.", "voice": "alba", "response_format": "mp3"}
    )
    assert mp3.status_code == 200
    assert mp3.headers["content-type"] == "audio/mpeg"
    assert len(mp3.content) > 100


def test_sse_streams_pcm_deltas(tmp_path):
    client, engine = make_client(tmp_path)
    response = client.post(
        "/v1/audio/speech",
        json={"input": "Hi.", "voice": "alba", "response_format": "pcm", "stream_format": "sse"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    deltas = [event for event in events if event["type"] == "speech.audio.delta"]
    assert len(deltas) == 2
    assert len(base64.b64decode(deltas[0]["audio"])) == 2400 * 2
    assert events[-1]["type"] == "speech.audio.done"
    assert events[-1]["usage"]["output_tokens"] > 0
    assert engine.calls[-1]["stream"] is True


def test_sse_wav_puts_header_in_first_delta(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.post(
        "/v1/audio/speech",
        json={"input": "Hi.", "voice": "alba", "response_format": "wav", "stream_format": "sse"},
    )
    deltas = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    audio = base64.b64decode(deltas[0]["audio"])
    assert audio[:4] == b"RIFF"
    assert len(audio) == 44 + 2400 * 2


def test_binary_stream_returns_progressive_wav(tmp_path):
    client, _ = make_client(tmp_path)
    response = client.post(
        "/v1/audio/speech",
        json={"input": "Hi.", "voice": "alba", "response_format": "wav", "stream": True},
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content[:4] == b"RIFF"
    assert len(response.content) == 44 + 4800 * 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_sse_falls_back_to_one_delta_for_mp3(tmp_path):
    client, engine = make_client(tmp_path)
    response = client.post(
        "/v1/audio/speech",
        json={"input": "Hi.", "voice": "alba", "response_format": "mp3", "stream_format": "sse"},
    )
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert len(events) == 2
    assert len(base64.b64decode(events[0]["audio"])) > 100
    assert events[-1]["type"] == "speech.audio.done"
    assert "stream" not in engine.calls[-1]

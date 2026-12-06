"""End-to-end smoke test against a running server: real model, cloned voice, buffered + SSE.

  uv run python scripts/smoke.py [base_url] [voice]

Exits nonzero if the server is not ready, the audio is empty/silent, or the stream is malformed.
"""

import base64
import io
import json
import sys
import time
import wave
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
VOICE = sys.argv[2] if len(sys.argv) > 2 else "Jelai"
TEXT = (
    "Hello, this is a smoke test of the VelvetVoice server, "
    "speaking in the cloned Jelai voice."
)


def wait_ready(timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urlopen(f"{BASE}/health", timeout=5) as response:
                health = json.load(response)
            if health.get("loaded"):
                return health
            print("waiting: model loading ...", flush=True)
        except URLError:
            print("waiting: server not up yet ...", flush=True)
        time.sleep(2)
    sys.exit(f"FAIL: server not ready after {timeout}s")


def speech(payload):
    request = Request(
        f"{BASE}/v1/audio/speech",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urlopen(request, timeout=900)


def check_wav(data, label):
    with wave.open(io.BytesIO(data)) as wav:
        rate = wav.getframerate()
        # A streamed WAV declares 0xFFFFFFFF; measure the samples actually present.
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)
    samples /= 32768
    rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
    seconds = samples.size / rate
    print(f"{label}: {seconds:.2f}s @ {rate} Hz, rms={rms:.4f}, bytes={len(data)}")
    assert data[:4] == b"RIFF", "not a WAV body"
    assert seconds > 0.5, "audio too short"
    assert rms > 0.001, "audio is silent"
    return seconds


def main():
    health = wait_ready()
    print("health:", json.dumps(health))

    start = time.perf_counter()
    with speech({"input": TEXT, "voice": VOICE, "response_format": "wav"}) as response:
        body = response.read()
        generated = float(response.headers.get("X-Generation-Seconds", 0))
    wall = time.perf_counter() - start
    seconds = check_wav(body, f"buffered {VOICE}")
    print(
        f"buffered: wall={wall:.2f}s generation={generated:.2f}s "
        f"realtime={seconds / wall:.1f}x -> smoke_jelai.wav"
    )
    with open("smoke_jelai.wav", "wb") as handle:
        handle.write(body)

    first_delta = None
    audio = bytearray()
    done = False
    start = time.perf_counter()
    with speech(
        {
            "input": TEXT,
            "voice": VOICE,
            "response_format": "wav",
            "stream_format": "sse",
        }
    ) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event["type"] == "speech.audio.delta":
                first_delta = first_delta or time.perf_counter() - start
                audio += base64.b64decode(event["audio"])
            elif event["type"] == "speech.audio.done":
                done = True
            elif event["type"] == "error":
                sys.exit(f"FAIL: stream error: {event['error']}")
    assert done, "SSE stream ended without speech.audio.done"
    stream_seconds = check_wav(bytes(audio), f"streamed {VOICE}")
    print(
        f"streamed: first delta {first_delta * 1000:.0f} ms, "
        f"{stream_seconds:.2f}s audio, realtime={stream_seconds / (time.perf_counter() - start):.1f}x"
    )
    print("PASS")


if __name__ == "__main__":
    main()

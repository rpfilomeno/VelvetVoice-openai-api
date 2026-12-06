"""Encode float waveforms to OpenAI's response formats; transcode with ffmpeg when needed."""

import io
import shutil
import struct
import subprocess
import wave

import numpy as np

MEDIA_TYPES = {
    "mp3": "audio/mpeg",
    "opus": "audio/ogg",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
}

_FFMPEG_OUTPUT = {
    "mp3": ["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"],
    "opus": ["-c:a", "libopus", "-b:a", "64k", "-f", "ogg"],
    "aac": ["-c:a", "aac", "-b:a", "128k", "-f", "adts"],
    "flac": ["-c:a", "flac", "-f", "flac"],
}

_PCM16LE = ["-c:a", "pcm_s16le", "-f", "s16le"]


class AudioEncodingError(RuntimeError):
    """ffmpeg is missing or refused the conversion; surfaced as HTTP 400."""


def to_pcm16(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def wav_from_pcm16(pcm: bytes, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(pcm)
    return buffer.getvalue()


def wav_stream_header(sample_rate: int) -> bytes:
    """WAV header with placeholder sizes so the body can be written while it is generated."""
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 0xFFFFFFFF, b"WAVE", b"fmt ", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16,
        b"data", 0xFFFFFFFF,
    )


def atempo_chain(speed: float) -> str:
    """atempo only accepts 0.5-100 per instance; chain filters for slower speeds."""
    stages = []
    while speed < 0.5:
        stages.append("atempo=0.5")
        speed /= 0.5
    stages.append(f"atempo={speed:.6g}")
    return ",".join(stages)


def _ffmpeg(samples: np.ndarray, sample_rate: int, speed: float, output_args, ffmpeg: str) -> bytes:
    binary = shutil.which(ffmpeg)
    if binary is None:
        raise AudioEncodingError(
            "This response_format (or speed != 1.0) needs ffmpeg on PATH (or set FFMPEG_BINARY)."
        )
    command = [
        binary, "-hide_banner", "-loglevel", "error",
        "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
    ]
    if speed != 1.0:
        command += ["-filter:a", atempo_chain(speed)]
    command += list(output_args) + ["pipe:1"]
    result = subprocess.run(
        command, input=np.asarray(samples, dtype="<f4").tobytes(), capture_output=True
    )
    if result.returncode != 0 or not result.stdout:
        detail = result.stderr.decode(errors="replace").strip() or "ffmpeg produced no audio"
        raise AudioEncodingError(f"ffmpeg failed: {detail}")
    return result.stdout


def encode(
    samples: np.ndarray, sample_rate: int, fmt: str, speed: float, ffmpeg: str
) -> bytes:
    if speed == 1.0:
        if fmt == "wav":
            return wav_from_pcm16(to_pcm16(samples), sample_rate)
        if fmt == "pcm":
            return to_pcm16(samples)
    # WAV is wrapped here rather than by ffmpeg: a pipe is unseekable, so its muxer would
    # write an unknown data length.
    if fmt in ("wav", "pcm"):
        pcm = _ffmpeg(samples, sample_rate, speed, _PCM16LE, ffmpeg)
        return wav_from_pcm16(pcm, sample_rate) if fmt == "wav" else pcm
    return _ffmpeg(samples, sample_rate, speed, _FFMPEG_OUTPUT[fmt], ffmpeg)

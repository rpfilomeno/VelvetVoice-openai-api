"""Cloned-voice storage: one reference WAV per voice id under the voices directory."""

import io
import re
import uuid
import wave
from pathlib import Path

# Mirrors information/characters.txt in the VelvetVoice repository.
PRESET_VOICES = (
    "alba", "anna", "azelma", "bill_boerst", "caro_davy", "charles", "cosette", "daan",
    "eponine", "estelle", "eve", "fantine", "george", "giovanni", "jane", "javert", "jean",
    "juergen", "lola", "marius", "mary", "michael", "paul", "peter_yearsley", "rafael",
    "stuart_bell", "vera",
)

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}$")


class VoiceError(ValueError):
    """Rejected voice upload; surfaced to the client as HTTP 400."""


class VoiceStore:
    def __init__(self, root: Path, max_bytes: int):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes

    def names(self) -> list[str]:
        return sorted(path.stem for path in self.root.glob("*.wav"))

    def path(self, name: str) -> Path | None:
        if not _NAME.match(name):
            return None
        candidate = self.root / f"{name}.wav"
        return candidate if candidate.is_file() else None

    def add(self, name: str | None, data: bytes) -> str:
        if len(data) > self.max_bytes:
            raise VoiceError(f"Voice file exceeds {self.max_bytes // (1024 * 1024)} MB.")
        name = (name or "").strip() or uuid.uuid4().hex[:8]
        if not _NAME.match(name):
            raise VoiceError(
                "Voice name must be 1-64 characters: letters, digits, space, '_', '.', '-'."
            )
        if name.lower() in PRESET_VOICES:
            raise VoiceError(f"'{name}' is a built-in voice; pick another name.")
        target = self.root / f"{name}.wav"
        if target.exists():
            raise VoiceError(f"Voice '{name}' already exists.")
        try:
            with wave.open(io.BytesIO(data)) as wav:
                channels, rate = wav.getnchannels(), wav.getframerate()
                seconds = wav.getnframes() / rate if rate else 0
        except (wave.Error, EOFError) as error:
            raise VoiceError(f"Voice must be an uncompressed PCM WAV file ({error}).") from error
        if channels not in (1, 2):
            raise VoiceError("Voice must be mono or stereo.")
        if seconds < 1:
            raise VoiceError("Voice reference must be at least 1 second; 3-10 seconds works best.")
        target.write_bytes(data)
        return name

    def delete(self, name: str) -> bool:
        target = self.path(name)
        if target is None:
            return False
        target.unlink()
        return True

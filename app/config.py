"""Environment-driven server configuration."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Settings:
    """Defaults are tuned for a 4 GB GPU; override with VELVET_* variables."""

    bundle: str = "small"
    device: str = "auto"
    codec: str = "48k"
    flow_gain: float = 1.1
    load_mode: str = "all"
    batch_size: int = 4
    cpu_threads: int = 4
    cache_dir: str = "./velvet_models"
    warmup: bool = True
    load_on_startup: bool = True
    api_key: str = ""
    voices_dir: Path = Path("voices")
    max_input_chars: int = 4096
    max_upload_mb: int = 20
    ffmpeg: str = "ffmpeg"

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        return cls(
            bundle=env.get("VELVET_BUNDLE", "small"),
            device=env.get("VELVET_DEVICE", "auto"),
            codec=env.get("VELVET_CODEC", "48k"),
            flow_gain=float(env.get("VELVET_FLOW_GAIN", "1.1")),
            load_mode=env.get("VELVET_LOAD_MODE", "all"),
            batch_size=int(env.get("VELVET_BATCH_SIZE", "4")),
            cpu_threads=int(env.get("VELVET_CPU_THREADS", "4")),
            cache_dir=env.get("VELVET_CACHE_DIR", "./velvet_models"),
            warmup=env.get("VELVET_WARMUP", "1") not in ("0", "false", "no"),
            load_on_startup=env.get("VELVET_LOAD_ON_STARTUP", "1") not in ("0", "false", "no"),
            api_key=env.get("VELVET_API_KEY", ""),
            voices_dir=Path(env.get("VELVET_VOICES_DIR", "voices")),
            max_input_chars=int(env.get("VELVET_MAX_INPUT_CHARS", "4096")),
            max_upload_mb=int(env.get("VELVET_MAX_UPLOAD_MB", "20")),
            ffmpeg=env.get("FFMPEG_BINARY", "ffmpeg"),
        )

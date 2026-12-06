"""VelvetVoice wrapper: lazy load, serialized GPU access, cached voice embeddings."""

import logging
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from .config import Settings
from .voices import VoiceStore

log = logging.getLogger("uvicorn.error")


class VelvetEngine:
    """One model, one lock. The GPU cannot synthesize two requests at once anyway."""

    def __init__(self, settings: Settings, store: VoiceStore):
        self.settings = settings
        self.store = store
        self.device = settings.device
        self.batch_size = settings.batch_size
        self.load_mode = settings.load_mode
        self.load_seconds: float | None = None
        self._lock = threading.Lock()
        self._model = None
        self._tts = None
        self._voices: dict[str, dict] = {}

    @property
    def loaded(self) -> bool:
        return self._tts is not None

    def load(self) -> None:
        with self._lock:
            if self._tts is not None:
                return
            device = self.settings.device
            if device == "auto":
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            start = time.perf_counter()
            model = self._load(device)
            tts = model.tts
            # VelvetVoice forces batch_size=32 on "cuda:0"; keep the configured (VRAM-safe) value.
            # 1 is required by streaming; generate() passes its batch size explicitly.
            tts.batch_size = 1
            self.batch_size = self.settings.batch_size
            self.device = str(tts.device)
            if self.settings.warmup and tts.device.type == "cuda":
                tts.warmup([self.settings.batch_size])
            self._model, self._tts = model, tts
            self.load_seconds = time.perf_counter() - start

    def _load(self, device: str):
        from velvet_tts import VelvetVoice

        kwargs = dict(
            bundle=self.settings.bundle,
            device=device,
            codec=self.settings.codec,
            batch_size=self.settings.batch_size,
            flow_gain=self.settings.flow_gain,
            cpu_threads=self.settings.cpu_threads,
            cache_dir=self.settings.cache_dir,
        )
        try:
            return VelvetVoice(load_mode=self.settings.load_mode, **kwargs)
        except (OSError, ImportError) as error:
            if self.settings.load_mode == "tts":
                raise
            # The optional llama.cpp normalizer/voice-library wheels can be built for a
            # newer CPU ISA than the host, which aborts the whole load.
            log.warning(
                "VelvetVoice load_mode=%s failed (%s); continuing with load_mode=tts: "
                "text normalization and text-prompted voices are unavailable.",
                self.settings.load_mode,
                error,
            )
            self.load_mode = "tts"
            return VelvetVoice(load_mode="tts", **kwargs)

    def _select_voice(self, key: str, source: str | Path, truncate: bool) -> None:
        state = self._voices.get(key)
        if state is not None:
            if self._tts.voice is not state:
                self._tts.voice = state
                # Cached CUDA graphs bake in the previous voice prefix.
                self._tts._runtimes.clear()
            return
        self._tts.use_voice(source, truncate=truncate)
        if len(self._voices) >= 64:
            self._voices.clear()
        self._voices[key] = self._tts.voice

    def forget_voice(self, name: str) -> None:
        self._voices.pop(name, None)

    @property
    def stream_sample_rate(self) -> int:
        """Streaming bypasses the 48 kHz enhancer and emits the codec's native rate."""
        return self._tts.stream_sample_rate if self._tts is not None else 24000

    def _prepare(self, text: str, voice: str, normalize: bool) -> str:
        clone = self.store.path(voice)
        self._select_voice(voice, clone or voice, truncate=clone is not None)
        if normalize:
            if self._model.normalizer is None:
                raise ValueError(
                    "Text normalization is not loaded; start with VELVET_LOAD_MODE=all."
                )
            text = self._model.normalize(text)
        return text

    def synthesize(
        self, text: str, voice: str, normalize: bool = False, seed: int = 101
    ) -> tuple[np.ndarray, int]:
        """Return mono float32 audio and its sample rate. Raises ValueError on bad input."""
        self.load()
        with self._lock:
            text = self._prepare(text, voice, normalize)
            result = self._tts.generate([text], batch_size=self.batch_size, seed=seed)
            return result.waveforms[0].float().numpy(), result.sample_rate

    def stream(
        self,
        text: str,
        voice: str,
        normalize: bool = False,
        seed: int = 101,
        chunk_frames: int = 4,
    ) -> Iterator[np.ndarray]:
        """Yield mono float32 chunks while the model is still generating.

        The lock is held for the whole stream, so a slow consumer delays other requests.
        """
        self.load()
        with self._lock:
            text = self._prepare(text, voice, normalize)
            for chunk in self._tts.stream(text, chunk_frames=chunk_frames, seed=seed):
                yield chunk.float().numpy()

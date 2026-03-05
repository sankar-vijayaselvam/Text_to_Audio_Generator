"""
app/core/model.py
Singleton loader for the NVIDIA MagpieTTS NeMo model.
The model is loaded once at startup and reused across all requests.
"""
from __future__ import annotations

import threading
from typing import Optional

import torch
from loguru import logger

from app.core.config import get_settings

# ── Speaker & Language constants ───────────────────────────────────────────────
SPEAKER_MAP: dict[str, int] = {
    "John":  0,   # Public-domain LibriVox voice
    "Sofia": 1,
    "Aria":  2,
    "Jason": 3,
    "Leo":   4,
}

LANGUAGE_MAP: dict[str, str] = {
    "en": "English",
    "es": "Spanish",
    "de": "German",
    "fr": "French",
    "it": "Italian",
    "vi": "Vietnamese",
    "zh": "Mandarin Chinese",
}

# Text normalisation supported for all languages except Vietnamese
TN_SUPPORTED_LANGUAGES: set[str] = {"en", "es", "de", "fr", "it", "zh"}


class ModelManager:
    """Thread-safe singleton that holds the loaded MagpieTTS model."""

    _instance: Optional["ModelManager"] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> "ModelManager":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._model = None
                    cls._instance._ready = False
        return cls._instance

    # ── Public interface ───────────────────────────────────────────────────────
    def load(self) -> None:
        """Load the model from HuggingFace Hub / local cache."""
        if self._ready:
            logger.info("Model already loaded — skipping.")
            return

        settings = get_settings()
        logger.info(f"Loading MagpieTTS model: {settings.model_name}")

        # Lazy import to avoid import-time NeMo overhead
        from nemo.collections.tts.models import MagpieTTSModel

        self._model = MagpieTTSModel.from_pretrained(settings.model_name)

        # Move to GPU if available and requested
        device = settings.device
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available — falling back to CPU.")
            device = "cpu"

        self._model = self._model.to(device)


        self._model.eval()
        self._device = device
        self._ready = True
        logger.info(
            f"✅ MagpieTTS model ready on {device.upper()} "
            f"({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})"
        )

    @property
    def model(self):
        if not self._ready:
            raise RuntimeError("Model is not loaded. Call ModelManager().load() first.")
        return self._model

    @property
    def device(self) -> str:
        return getattr(self, "_device", "cpu")

    @property
    def is_ready(self) -> bool:
        return self._ready


# Convenience module-level accessor
def get_model_manager() -> ModelManager:
    return ModelManager()
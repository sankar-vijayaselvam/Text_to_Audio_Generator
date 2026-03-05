"""
app/services/tts_service.py
Business logic for TTS synthesis: calls the model, saves WAV, returns metadata.
"""
from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf
import torch
from loguru import logger

from app.core.config import get_settings
from app.core.model import get_model_manager, SPEAKER_MAP, LANGUAGE_MAP
from app.schemas.tts import TTSRequest, TTSResponse


class TTSService:
    """Stateless service that delegates synthesis to the loaded model."""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._manager = get_model_manager()

    # ── Public API ─────────────────────────────────────────────────────────────
    async def synthesise(self, request: TTSRequest) -> Tuple[Path, TTSResponse]:
        """
        Asynchronously synthesise speech from text.

        Returns:
            (wav_path, response_metadata)
        """
        logger.info(
            f"TTS request | speaker={request.speaker} | lang={request.language} "
            f"| TN={request.apply_text_normalization} | chars={len(request.text)}"
        )

        # Run heavy inference in a thread-pool so we don't block the event loop
        wav_path, duration = await asyncio.get_event_loop().run_in_executor(
            None,
            self._run_inference,
            request,
        )

        response = TTSResponse(
            filename=wav_path.name,
            speaker=request.speaker,
            language=request.language,
            language_name=LANGUAGE_MAP[request.language],
            duration_seconds=round(duration, 3),
            sample_rate=self._settings.sample_rate,
            text_normalization_applied=request.apply_text_normalization,
        )

        logger.info(
            f"✅ Synthesis complete | file={wav_path.name} | duration={duration:.2f}s"
        )
        return wav_path, response

    # ── Private helpers ────────────────────────────────────────────────────────
    def _run_inference(self, request: TTSRequest) -> Tuple[Path, float]:
        """Blocking call to the NeMo model — runs inside a thread-pool executor."""
        model = self._manager.model
        speaker_idx = SPEAKER_MAP[request.speaker]

        with torch.no_grad():
            audio_tensor, audio_len = model.do_tts(
                request.text,
                language=request.language,
                apply_TN=request.apply_text_normalization,
                speaker_index=speaker_idx,
            )

        # audio_tensor shape: [1, T] or [T]
        audio_np: np.ndarray = audio_tensor.squeeze().cpu().float().numpy()

        wav_path = self._save_wav(audio_np, request)
        duration = len(audio_np) / self._settings.sample_rate
        return wav_path, duration

    def _save_wav(self, audio_np: np.ndarray, request: TTSRequest) -> Path:
        """Persist the numpy audio array to a unique WAV file."""
        unique_id = uuid.uuid4().hex[:8]
        filename = f"{request.speaker}_{request.language}_{unique_id}.wav"
        wav_path = self._settings.output_path / filename

        sf.write(str(wav_path), audio_np, samplerate=self._settings.sample_rate)
        logger.debug(f"Saved WAV: {wav_path} ({len(audio_np)} samples)")
        return wav_path
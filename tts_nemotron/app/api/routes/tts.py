"""
app/api/routes/tts.py
FastAPI router — TTS synthesis & utility endpoints.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger

from app.core.model import get_model_manager, SPEAKER_MAP, LANGUAGE_MAP
from app.schemas.tts import (
    TTSRequest,
    TTSResponse,
    HealthResponse,
    ErrorResponse,
)
from app.services.tts_service import TTSService

router = APIRouter(prefix="/api/v1", tags=["TTS"])


# ── Dependency ─────────────────────────────────────────────────────────────────
def get_tts_service() -> TTSService:
    return TTSService()


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns service health and model readiness.",
)
async def health_check() -> HealthResponse:
    manager = get_model_manager()
    return HealthResponse(
        status="ok" if manager.is_ready else "initialising",
        model_loaded=manager.is_ready,
        device=manager.device,
        available_speakers=list(SPEAKER_MAP.keys()),
        available_languages=LANGUAGE_MAP,
    )


@router.post(
    "/synthesise",
    summary="Synthesise speech — returns JSON metadata",
    description=(
        "Synthesise speech from the provided text and save it as a WAV file on the server. "
        "Retrieve the audio via GET /audio/{filename}."
    ),
    response_model=TTSResponse,
    responses={
        503: {"model": ErrorResponse, "description": "Model not yet loaded"},
        422: {"description": "Validation error"},
        500: {"model": ErrorResponse, "description": "Inference error"},
    },
)
async def synthesise(
    request: TTSRequest,
    service: TTSService = Depends(get_tts_service),
) -> TTSResponse:
    _ensure_model_ready()

    try:
        _, response = await service.synthesise(request)
        return response
    except Exception as exc:
        logger.exception(f"Synthesis failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Synthesis error: {str(exc)}",
        )


@router.post(
    "/synthesise/stream",
    summary="Synthesise speech — streams WAV file directly",
    description=(
        "Synthesise speech and stream the resulting WAV file back to the client. "
        "Ideal for direct browser playback or download."
    ),
    response_class=FileResponse,
    responses={
        200: {"content": {"audio/wav": {}}, "description": "WAV audio file"},
        503: {"model": ErrorResponse, "description": "Model not yet loaded"},
        500: {"model": ErrorResponse, "description": "Inference error"},
    },
)
async def synthesise_stream(
    request: TTSRequest,
    service: TTSService = Depends(get_tts_service),
) -> FileResponse:
    _ensure_model_ready()

    try:
        wav_path, response = await service.synthesise(request)
    except Exception as exc:
        logger.exception(f"Synthesis (stream) failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Synthesis error: {str(exc)}",
        )

    return FileResponse(
        path=str(wav_path),
        media_type="audio/wav",
        filename=wav_path.name,
        headers={
            "X-Speaker": response.speaker,
            "X-Language": response.language,
            "X-Duration-Seconds": str(response.duration_seconds),
        },
    )


@router.get(
    "/audio/{filename}",
    summary="Download a generated audio file",
    response_class=FileResponse,
    responses={
        200: {"content": {"audio/wav": {}}, "description": "WAV audio file"},
        404: {"description": "File not found"},
    },
)
async def get_audio(filename: str) -> FileResponse:
    from app.core.config import get_settings
    settings = get_settings()
    wav_path: Path = settings.output_path / filename

    if not wav_path.exists() or not wav_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Audio file '{filename}' not found.",
        )

    return FileResponse(
        path=str(wav_path),
        media_type="audio/wav",
        filename=filename,
    )


@router.get(
    "/speakers",
    summary="List available speakers",
    response_model=dict,
)
async def list_speakers() -> dict:
    return {
        "speakers": [
            {"name": name, "index": idx}
            for name, idx in SPEAKER_MAP.items()
        ]
    }


@router.get(
    "/languages",
    summary="List supported languages",
    response_model=dict,
)
async def list_languages() -> dict:
    return {
        "languages": [
            {"code": code, "name": name}
            for code, name in LANGUAGE_MAP.items()
        ]
    }


# ── Helpers ────────────────────────────────────────────────────────────────────
def _ensure_model_ready() -> None:
    if not get_model_manager().is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="TTS model is still loading. Please retry in a moment.",
        )
"""
app/schemas/tts.py
Pydantic v2 request & response models for the TTS API.
"""
from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator

from app.core.model import SPEAKER_MAP, LANGUAGE_MAP, TN_SUPPORTED_LANGUAGES

SpeakerName = Literal["John", "Sofia", "Aria", "Jason", "Leo"]
LanguageCode = Literal["en", "es", "de", "fr", "it", "vi", "zh"]


class TTSRequest(BaseModel):
    """Payload for a single TTS synthesis request."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Text to synthesise. Supports long-form (multi-paragraph) input.",
        examples=["Hello! This is a test of the MagpieTTS multilingual model."],
    )
    language: LanguageCode = Field(
        default="en",
        description="BCP-47 language code.",
    )
    speaker: SpeakerName = Field(
        default="Aria",
        description="Speaker identity.",
    )
    apply_text_normalization: Optional[bool] = Field(
        default=None,
        description=(
            "Apply NeMo text normalisation (numbers → words, abbreviations, etc.). "
            "Defaults to True for all languages except Vietnamese (vi)."
        ),
    )

    @field_validator("apply_text_normalization", mode="before")
    @classmethod
    def default_tn(cls, v, info):
        """Auto-set TN based on language when the caller passes None."""
        if v is None:
            lang = info.data.get("language", "en")
            return lang in TN_SUPPORTED_LANGUAGES
        return v

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "Gravity is the curvature of spacetime, as described by Einstein's general relativity.",
                    "language": "en",
                    "speaker": "Aria",
                    "apply_text_normalization": True,
                }
            ]
        }
    }


class TTSResponse(BaseModel):
    """Successful synthesis metadata returned alongside the audio file."""

    filename: str = Field(description="Generated WAV filename.")
    speaker: str
    language: str
    language_name: str
    duration_seconds: float = Field(description="Duration of the generated audio.")
    sample_rate: int
    text_normalization_applied: bool


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    available_speakers: list[str]
    available_languages: dict[str, str]


class ErrorResponse(BaseModel):
    detail: str
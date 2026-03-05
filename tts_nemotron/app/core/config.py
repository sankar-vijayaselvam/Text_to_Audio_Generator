"""
app/core/config.py
Application settings loaded from environment / .env file.
"""
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # Application
    app_name: str = "NeMo MagpieTTS API"
    app_version: str = "1.0.0"
    debug: bool = False

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1

    # Model
    model_name: str = "nvidia/magpie_tts_multilingual_357m"
    device: str = "cuda"          # "cuda" | "cpu"
    model_precision: str = "fp16" # "fp16" | "fp32"

    # Audio output
    output_dir: str = "outputs"
    sample_rate: int = 22050
    audio_format: str = "wav"

    # Logging
    log_level: str = "INFO"
    log_file: str = "logs/app.log"

    # ── Derived helpers ────────────────────────────────────────────────────────
    @property
    def output_path(self) -> Path:
        p = Path(self.output_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def log_path(self) -> Path:
        p = Path(self.log_file).parent
        p.mkdir(parents=True, exist_ok=True)
        return Path(self.log_file)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
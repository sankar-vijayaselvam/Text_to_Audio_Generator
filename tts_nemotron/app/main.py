"""
app/main.py
FastAPI application factory.
Model is loaded once during the lifespan startup event.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.core.model import get_model_manager
from app.api.routes.tts import router as tts_router


# ── Lifespan ───────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load the TTS model at startup; cleanup on shutdown."""
    setup_logging()
    settings = get_settings()
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")

    # Load model synchronously (blocking) in the startup phase
    # This ensures the model is ready before any request is accepted
    import asyncio
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, get_model_manager().load)

    yield  # ── application running ──

    logger.info("Shutting down TTS API.")


# ── Application factory ────────────────────────────────────────────────────────
def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Production-ready Text-to-Speech API powered by "
            "**NVIDIA MagpieTTS Multilingual 357M** via NeMo Toolkit.\n\n"
            "Supports **5 speakers** × **7 languages** with optional text normalisation."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ── CORS ──────────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Restrict in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Global exception handler ───────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.exception(f"Unhandled exception: {exc}")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected server error occurred."},
        )

    # ── Routers ────────────────────────────────────────────────────────────────
    app.include_router(tts_router)

    # ── Root redirect ──────────────────────────────────────────────────────────
    @app.get("/", include_in_schema=False)
    async def root():
        return {"message": f"{settings.app_name} is running. Visit /docs for the API."}

    return app


app = create_app()
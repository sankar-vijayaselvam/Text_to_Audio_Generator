"""
run.py
Entry point — starts the Uvicorn server.
Usage:  python run.py
"""
import uvicorn
from app.core.config import get_settings

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        workers=settings.workers,  # Keep at 1 — model is GPU-bound
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
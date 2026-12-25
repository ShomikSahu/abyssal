"""FastAPI application entrypoint for ABYSSAL."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.inference import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    AbyssalInferenceService,
)
from backend.routes import router as api_router

logger = logging.getLogger("abyssal.backend")

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def _get_cors_origins() -> List[str]:
    env_origins = os.environ.get("ABYSSAL_CORS_ORIGINS", "").strip()
    if not env_origins:
        return DEFAULT_CORS_ORIGINS
    return [o.strip() for o in env_origins.split(",") if o.strip()]


def create_app(
    model_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
) -> FastAPI:
    """Create and configure the ABYSSAL FastAPI application."""
    resolved_model = model_path or DEFAULT_MODEL_PATH
    resolved_meta = metadata_path or DEFAULT_METADATA_PATH

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        service = AbyssalInferenceService(
            model_path=resolved_model,
            metadata_path=resolved_meta,
        )
        try:
            service.load()
            logger.info("Loaded ABYSSAL autoencoder model at startup.")
        except Exception:
            logger.exception("Failed to load ABYSSAL autoencoder model at startup.")
        application.state.inference_service = service
        yield

    application = FastAPI(
        title="ABYSSAL Reconstruction API",
        description=(
            "FastAPI inference backend for the ABYSSAL Convolutional Autoencoder "
            "bathymetric image reconstruction prototype."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=_get_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        logger.exception("Unhandled backend error.")
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected server error occurred during processing."},
        )

    application.include_router(api_router)
    return application


app = create_app()

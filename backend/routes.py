"""API route definitions for the ABYSSAL FastAPI backend."""

from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status

from backend.inference import (
    AbyssalInferenceService,
    ImageValidationError,
    ModelNotLoadedError,
)
from backend.schemas import (
    HealthResponse,
    ModelInfoResponse,
    ReconstructionResponse,
)

router = APIRouter(prefix="/api", tags=["abyssal"])


def _get_service(request: Request) -> AbyssalInferenceService:
    service = getattr(request.app.state, "inference_service", None)
    if service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference service is not initialized.",
        )
    return service


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Return service health and model load status."""
    return _get_service(request).get_health()


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    """Return verified architecture, parameter counts, and baseline metadata."""
    try:
        return _get_service(request).get_model_info()
    except ModelNotLoadedError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Trained autoencoder model is not currently loaded.",
        )


@router.post("/reconstruction", response_model=ReconstructionResponse)
async def reconstruct_image(
    request: Request,
    file: UploadFile = File(...),
) -> ReconstructionResponse:
    """Accept a bathymetric image upload, run autoencoder inference, and return images + metrics."""
    service = _get_service(request)
    raw_bytes = await file.read()

    try:
        return service.reconstruct_bytes(raw_bytes, filename=file.filename or "upload.png")
    except ImageValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except ModelNotLoadedError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Trained autoencoder model is not currently loaded.",
        )

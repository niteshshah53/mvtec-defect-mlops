"""HTTP API that inspects product images."""

from __future__ import annotations

import json
import logging
import secrets
import threading
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from mvtec_defect.serving.drift import DriftMonitor
from mvtec_defect.serving.images import InvalidImageError, heatmap_overlay, load_image
from mvtec_defect.serving.metrics import ServiceMetrics
from mvtec_defect.serving.model import DefectModel, Prediction, load_models
from mvtec_defect.serving.settings import Settings

logger = logging.getLogger("mvtec_defect.serving")


# Room for the multipart headers around the file itself.
MULTIPART_OVERHEAD = 64 * 1024


class UploadLimit:
    """Reject large uploads before the server reads them.

    FastAPI reads the whole request before it calls an endpoint or checks the API key.
    Without this, anybody could fill the disk.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Check the announced size of POST requests."""
        if scope["type"] == "http" and scope["method"] == "POST":
            length = Headers(scope=scope).get("content-length", "")
            error = None
            if not length.isdecimal():
                error = JSONResponse({"detail": "Content-Length is required."}, 411)
            elif int(length) > self.max_bytes + MULTIPART_OVERHEAD:
                error = JSONResponse({"detail": "The upload is too large."}, 413)
            if error is not None:
                await error(scope, receive, send)
                return
        await self.app(scope, receive, send)


class PredictionResponse(BaseModel):
    """Result of one inspection."""

    request_id: str
    category: str
    model_version: str
    is_defective: bool
    score: float
    threshold: float
    inference_ms: float


class ModelResponse(BaseModel):
    """Description of a loaded model."""

    category: str
    version: str
    threshold: float
    input_size: tuple[int, int]
    training: dict[str, str | int | float]


class Inspector:
    """Loaded models together with monitoring and a limit for parallel work."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.models = load_models(settings.models_dir, settings.threads_per_request)
        self.monitors = {
            name: DriftMonitor(model.reference, settings.drift_window)
            for name, model in self.models.items()
        }
        self.metrics = ServiceMetrics(self.monitors)
        self._slots = threading.BoundedSemaphore(settings.max_parallel_requests)

    def reject(self, status: int, reason: str, detail: str) -> HTTPException:
        """Count a rejected request and return the matching error."""
        self.metrics.rejected.labels(reason).inc()
        headers = {"Retry-After": "1"} if status == 503 else None
        return HTTPException(status, detail, headers)

    def model(self, category: str) -> DefectModel:
        """Return the model of a category or raise a 404 error."""
        if category not in self.models:
            known = ", ".join(self.models)
            raise self.reject(
                404, "unknown_category", f"Unknown category. Available: {known}."
            )
        return self.models[category]

    def inspect(
        self, category: str, upload: UploadFile
    ) -> tuple[str, DefectModel, Image.Image, Prediction]:
        """Validate the upload, run the model and record the result."""
        model = self.model(category)
        limit = self.settings.max_upload_bytes
        data = upload.file.read(limit + 1)
        if len(data) > limit:
            raise self.reject(413, "too_large", "The file is too large.")

        # Decoding needs memory as well, so it also happens inside the limit.
        if not self._slots.acquire(timeout=self.settings.queue_timeout_seconds):
            raise self.reject(503, "busy", "All workers are busy. Try again later.")
        try:
            image = load_image(data)
            prediction = model.predict(image)
        except InvalidImageError as err:
            raise self.reject(422, "invalid_image", str(err)) from err
        finally:
            self._slots.release()

        result = "defective" if prediction.is_defective else "good"
        self.monitors[category].add(prediction.statistics)
        self.metrics.predictions.labels(category, result).inc()
        self.metrics.scores.labels(category).observe(prediction.score)
        self.metrics.inference_seconds.labels(category).observe(
            prediction.inference_seconds
        )
        request_id = uuid.uuid4().hex
        logger.info(
            json.dumps(
                {
                    "event": "prediction",
                    "request_id": request_id,
                    "category": category,
                    "model_version": model.version,
                    "result": result,
                    "score": round(prediction.score, 4),
                    "inference_ms": round(prediction.inference_seconds * 1000, 1),
                }
            )
        )
        return request_id, model, image, prediction


def get_inspector(request: Request) -> Inspector:
    """Return the inspector that was created at startup."""
    return request.app.state.inspector


InspectorDep = Annotated[Inspector, Depends(get_inspector)]


def require_api_key(
    inspector: InspectorDep,
    key: Annotated[
        str | None, Depends(APIKeyHeader(name="X-API-Key", auto_error=False))
    ],
) -> None:
    """Check the API key if one is configured."""
    expected = inspector.settings.api_key
    if expected is None:
        return
    if key is None or not secrets.compare_digest(
        key.encode(), expected.get_secret_value().encode()
    ):
        raise inspector.reject(401, "unauthorized", "Missing or wrong API key.")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create the application. Models are loaded when it starts."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.inspector = Inspector(settings)
        yield

    app = FastAPI(
        title="Industrial Defect Detection API",
        description="Finds defects on product images with PatchCore models.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(UploadLimit, max_bytes=settings.max_upload_bytes)
    protected = [Depends(require_api_key)]

    @app.get("/health/live", tags=["operations"])
    def live() -> dict[str, str]:
        """Return 200 while the process runs."""
        return {"status": "ok"}

    @app.get("/health/ready", tags=["operations"])
    def ready(inspector: InspectorDep) -> dict[str, list[str]]:
        """Return 200 when all models are loaded."""
        return {"categories": list(inspector.models)}

    @app.get("/metrics", tags=["operations"])
    def metrics(inspector: InspectorDep) -> Response:
        """Return the metrics in the Prometheus format."""
        return Response(
            generate_latest(inspector.metrics.registry), media_type=CONTENT_TYPE_LATEST
        )

    @app.get("/v1/models", tags=["inspection"], dependencies=protected)
    def models(inspector: InspectorDep) -> list[ModelResponse]:
        """List the loaded models."""
        return [
            ModelResponse(
                category=model.category,
                version=model.version,
                threshold=model.threshold,
                input_size=model.input_size,
                training=model.metadata["training"],
            )
            for model in inspector.models.values()
        ]

    @app.post("/v1/inspect/{category}", tags=["inspection"], dependencies=protected)
    def inspect(
        category: str, file: UploadFile, inspector: InspectorDep
    ) -> PredictionResponse:
        """Decide whether the part in the image is defective."""
        request_id, model, _, prediction = inspector.inspect(category, file)
        return PredictionResponse(
            request_id=request_id,
            category=category,
            model_version=model.version,
            is_defective=prediction.is_defective,
            score=round(prediction.score, 4),
            threshold=model.threshold,
            inference_ms=round(prediction.inference_seconds * 1000, 1),
        )

    @app.post(
        "/v1/inspect/{category}/heatmap",
        tags=["inspection"],
        dependencies=protected,
        response_class=Response,
        responses={200: {"content": {"image/png": {}}}},
    )
    def heatmap(category: str, file: UploadFile, inspector: InspectorDep) -> Response:
        """Return the image with suspicious areas marked in red."""
        request_id, _, image, prediction = inspector.inspect(category, file)
        return Response(
            heatmap_overlay(image, prediction.anomaly_map),
            media_type="image/png",
            headers={
                "X-Request-ID": request_id,
                "X-Defective": str(prediction.is_defective).lower(),
            },
        )

    return app

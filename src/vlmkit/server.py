"""FastAPI service exposing every task over HTTP (multipart image upload)."""

from __future__ import annotations

from typing import Any, List, Optional

try:
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
except ImportError as exc:  # pragma: no cover - exercised only without extras
    raise ImportError(
        'The REST API needs extra packages: pip install "vlm-vision-toolkit[server]"'
    ) from exc

from . import __version__
from .image_io import load_image


def _split(csv: str) -> List[str]:
    return [item.strip() for item in csv.split(",") if item.strip()]


async def _read_image(upload: UploadFile):
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty image upload")
    try:
        return load_image(data)
    except Exception as exc:  # PIL raises several error types for bad input
        raise HTTPException(status_code=400, detail=f"could not decode image: {exc}") from exc


def create_app(kit: Optional[Any] = None, device: str = "auto") -> FastAPI:
    """Build the app. Pass ``kit`` to inject a toolkit (used by tests)."""
    if kit is None:
        from .toolkit import VisionToolkit

        kit = VisionToolkit(device=device)

    app = FastAPI(
        title="VLM Vision Toolkit",
        version=__version__,
        description="Zero-shot classification, detection, captioning and VQA with pretrained VLMs.",
    )

    @app.get("/health")
    def health():
        return {"status": "ok", "device": getattr(kit, "device", "unknown")}

    @app.post("/classify")
    async def classify(
        image: UploadFile = File(...),
        labels: str = Form(..., description="comma-separated labels"),
        top_k: Optional[int] = Form(None),
    ):
        img = await _read_image(image)
        try:
            results = kit.classify(img, _split(labels), top_k=top_k)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"labels": [r.to_dict() for r in results]}

    @app.post("/detect")
    async def detect(
        image: UploadFile = File(...),
        queries: str = Form(..., description="comma-separated text queries"),
        threshold: float = Form(0.1),
    ):
        img = await _read_image(image)
        try:
            results = kit.detect(img, _split(queries), threshold=threshold)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"detections": [d.to_dict() for d in results], "width": img.width, "height": img.height}

    @app.post("/caption")
    async def caption(image: UploadFile = File(...), prompt: Optional[str] = Form(None)):
        img = await _read_image(image)
        return {"caption": kit.caption(img, prompt=prompt)}

    @app.post("/vqa")
    async def vqa(
        image: UploadFile = File(...),
        question: str = Form(...),
        top_k: int = Form(3),
    ):
        img = await _read_image(image)
        try:
            results = kit.answers(img, question, top_k=top_k)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"answers": [a.to_dict() for a in results]}

    return app


def serve(host: str = "127.0.0.1", port: int = 8000, device: str = "auto") -> None:
    import uvicorn

    uvicorn.run(create_app(device=device), host=host, port=port)

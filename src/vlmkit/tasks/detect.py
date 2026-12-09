"""Open-vocabulary object detection with OWL-ViT / OWLv2."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from ..image_io import ImageSource, load_image
from ..types import BBox, Detection


def _to_detection(raw: Dict[str, Any]) -> Detection:
    box = raw["box"]
    return Detection(
        label=str(raw["label"]),
        score=float(raw["score"]),
        box=BBox(
            xmin=float(box["xmin"]),
            ymin=float(box["ymin"]),
            xmax=float(box["xmax"]),
            ymax=float(box["ymax"]),
        ),
    )


def non_max_suppression(detections: Sequence[Detection], iou_threshold: float) -> List[Detection]:
    """Per-label greedy NMS: drop boxes overlapping a better box of the same label."""
    kept: List[Detection] = []
    for det in sorted(detections, key=lambda d: d.score, reverse=True):
        if all(k.label != det.label or k.box.iou(det.box) < iou_threshold for k in kept):
            kept.append(det)
    return kept


def detect(
    pipe: Any,
    image: ImageSource,
    queries: Sequence[str],
    *,
    threshold: float = 0.1,
    nms_iou: float = 0.5,
    max_detections: int = 100,
) -> List[Detection]:
    """Find every region matching any of the free-text ``queries``.

    OWLv2 scores each candidate box against each text query independently,
    so overlapping boxes for the same object are common; ``nms_iou`` removes
    them (set it to ``1.0`` to keep everything).
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if not 0.0 <= nms_iou <= 1.0:
        raise ValueError("nms_iou must be between 0 and 1")
    cleaned = [q.strip() for q in queries if q.strip()]
    if not cleaned:
        raise ValueError("Provide at least one text query")

    raw = pipe(load_image(image), candidate_labels=cleaned, threshold=threshold)
    detections = [_to_detection(r) for r in raw if float(r["score"]) >= threshold]
    if nms_iou < 1.0:
        detections = non_max_suppression(detections, nms_iou)
    detections.sort(key=lambda d: d.score, reverse=True)
    return detections[:max_detections]

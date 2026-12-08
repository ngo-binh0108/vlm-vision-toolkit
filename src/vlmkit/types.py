"""Plain result types returned by every task."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class Label:
    """A text label with a confidence score."""

    label: str
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BBox:
    """Axis-aligned box in absolute pixel coordinates."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def width(self) -> float:
        return max(0.0, self.xmax - self.xmin)

    @property
    def height(self) -> float:
        return max(0.0, self.ymax - self.ymin)

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.xmin, self.ymin, self.xmax, self.ymax)

    def iou(self, other: "BBox") -> float:
        """Intersection-over-union with another box."""
        ix = max(0.0, min(self.xmax, other.xmax) - max(self.xmin, other.xmin))
        iy = max(0.0, min(self.ymax, other.ymax) - max(self.ymin, other.ymin))
        inter = ix * iy
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


@dataclass(frozen=True)
class Detection:
    """A detected object: which query matched, how confidently, and where."""

    label: str
    score: float
    box: BBox

    def to_dict(self) -> Dict[str, Any]:
        return {"label": self.label, "score": self.score, "box": asdict(self.box)}


@dataclass(frozen=True, eq=False)
class Mask:
    """A per-pixel segmentation for one text prompt.

    ``mask`` is a boolean ``numpy`` array of shape ``(height, width)``;
    ``score`` is the peak per-pixel probability for the prompt.
    """

    label: str
    score: float
    mask: Any

    @property
    def coverage(self) -> float:
        """Fraction of the image covered by the mask (0 to 1)."""
        return float(self.mask.mean()) if self.mask.size else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {"label": self.label, "score": self.score, "coverage": self.coverage}

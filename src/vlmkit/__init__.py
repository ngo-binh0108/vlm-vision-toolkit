"""Zero-shot computer vision with pretrained vision-language models."""

__version__ = "0.1.0"

from .types import BBox, Detection, Label  # noqa: E402

__all__ = ["BBox", "Detection", "Label", "__version__"]

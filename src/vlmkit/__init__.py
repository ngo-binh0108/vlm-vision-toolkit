"""Zero-shot computer vision with pretrained vision-language models."""

__version__ = "0.1.0"

from .toolkit import VisionToolkit  # noqa: E402
from .types import BBox, Detection, Label  # noqa: E402

__all__ = ["BBox", "Detection", "Label", "VisionToolkit", "__version__"]

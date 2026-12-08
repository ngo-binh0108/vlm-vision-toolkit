"""Text-guided segmentation with CLIPSeg: a pixel mask for each prompt."""

from __future__ import annotations

from typing import Any, List, Sequence

import numpy as np

from ..image_io import ImageSource, load_image
from ..types import Mask


def segment(
    pipe: Any,
    image: ImageSource,
    prompts: Sequence[str],
    *,
    threshold: float = 0.4,
) -> List[Mask]:
    """Segment the regions of ``image`` described by each text prompt.

    Unlike detection, which returns boxes, this returns a per-pixel mask,
    which suits amorphous regions ("the sky", "grass", "a shadow").
    Pixels whose probability reaches ``threshold`` are included. Masks are
    returned in prompt order; a prompt with no matching pixels gets an empty
    mask rather than being dropped.
    """
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1 (exclusive)")
    cleaned = [p.strip() for p in prompts if p.strip()]
    if not cleaned:
        raise ValueError("Provide at least one text prompt")

    img = load_image(image)
    probs = np.asarray(pipe(img, cleaned), dtype=np.float32)
    expected = (len(cleaned), img.height, img.width)
    if probs.shape != expected:
        raise RuntimeError(f"Segmentation backend returned shape {probs.shape}, expected {expected}")

    return [
        Mask(label=label, score=float(prob.max()), mask=prob >= threshold)
        for label, prob in zip(cleaned, probs)
    ]

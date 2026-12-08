"""Draw detection boxes and segmentation masks onto images."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .types import Detection, Mask

Color = Tuple[int, int, int]

PALETTE: Sequence[Color] = (
    (230, 25, 75),
    (60, 180, 75),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
)


def _colors_for(labels: Sequence[str]) -> Dict[str, Color]:
    colors: Dict[str, Color] = {}
    for label in labels:
        if label not in colors:
            colors[label] = PALETTE[len(colors) % len(PALETTE)]
    return colors


def draw_detections(
    image: Image.Image,
    detections: Sequence[Detection],
    *,
    line_width: int = 3,
    show_scores: bool = True,
) -> Image.Image:
    """Return a copy of ``image`` with labelled boxes; the input is untouched."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    colors = _colors_for([d.label for d in detections])

    for det in detections:
        color = colors[det.label]
        draw.rectangle(det.box.as_tuple(), outline=color, width=line_width)
        caption = f"{det.label} {det.score:.2f}" if show_scores else det.label
        left, top, right, bottom = draw.textbbox((0, 0), caption, font=font)
        text_w, text_h = right - left, bottom - top
        x = det.box.xmin
        y = max(0.0, det.box.ymin - text_h - 4)
        draw.rectangle((x, y, x + text_w + 4, y + text_h + 4), fill=color)
        draw.text((x + 2, y + 2), caption, fill=(255, 255, 255), font=font)
    return canvas


def draw_masks(
    image: Image.Image,
    masks: Sequence[Mask],
    *,
    alpha: float = 0.5,
    show_labels: bool = True,
) -> Image.Image:
    """Return a copy of ``image`` with each mask tinted in its own colour.

    Labels are written at the centre of mass of each non-empty mask.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    out = base.copy()
    colors = _colors_for([m.label for m in masks])
    for m in masks:
        region = np.asarray(m.mask, dtype=bool)
        if region.shape != base.shape[:2]:
            raise ValueError(f"mask for {m.label!r} has shape {region.shape}, image is {base.shape[:2]}")
        out[region] = (1 - alpha) * out[region] + alpha * np.asarray(colors[m.label], dtype=np.float32)

    canvas = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    if show_labels:
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        for m in masks:
            ys, xs = np.nonzero(m.mask)
            if len(xs) == 0:
                continue
            cx, cy = float(xs.mean()), float(ys.mean())
            left, top, right, bottom = draw.textbbox((0, 0), m.label, font=font)
            w, h = right - left, bottom - top
            x0, y0 = cx - w / 2 - 2, cy - h / 2 - 2
            draw.rectangle((x0, y0, x0 + w + 4, y0 + h + 4), fill=colors[m.label])
            draw.text((x0 + 2, y0 + 2), m.label, fill=(255, 255, 255), font=font)
    return canvas

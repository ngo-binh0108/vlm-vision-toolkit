"""Draw detection results onto images."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from .types import Detection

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

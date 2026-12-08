"""Regenerate the example images in docs/images/ with the real models.

    pip install -e ".[models]"
    python scripts/make_readme_images.py

Every number and string in the images comes from a live model run on the
sample photo; nothing is hand-written.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import List, Sequence

from PIL import Image, ImageDraw, ImageFont

from vlmkit import VisionToolkit
from vlmkit.image_io import load_image
from vlmkit.types import Label
from vlmkit.visualize import draw_detections, draw_masks

# COCO val2017 #39769: two cats on a pink couch with remote controls (CC BY 4.0 dataset).
SAMPLE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"
OUT = Path(__file__).resolve().parent.parent / "docs" / "images"

SURFACE = (255, 255, 255)
TEXT_PRIMARY = (25, 25, 25)
TEXT_SECONDARY = (102, 102, 102)
SERIES = (37, 125, 224)  # single-series bar colour
GRID = (230, 230, 230)

PANEL_W = 440
PHOTO_H = 360
PAD = 24


def font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def side_by_side(photo: Image.Image, title: str) -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
    """Photo on the left, white panel on the right with a title. Returns (canvas, draw, panel_x)."""
    scale = PHOTO_H / photo.height
    thumb = photo.resize((round(photo.width * scale), PHOTO_H))
    canvas = Image.new("RGB", (thumb.width + PANEL_W, PHOTO_H), SURFACE)
    canvas.paste(thumb, (0, 0))
    draw = ImageDraw.Draw(canvas)
    x = thumb.width + PAD
    draw.text((x, PAD), title, fill=TEXT_PRIMARY, font=font(20))
    return canvas, draw, x


def bar_panel(photo: Image.Image, title: str, subtitle: str, labels: Sequence[Label]) -> Image.Image:
    canvas, draw, x = side_by_side(photo, title)
    draw.text((x, PAD + 28), subtitle, fill=TEXT_SECONDARY, font=font(13))
    label_w, value_w = 150, 56
    bar_x0 = x + label_w
    bar_max = PANEL_W - PAD * 2 - label_w - value_w
    row_h, top = 40, PAD + 76
    # Baseline at zero.
    draw.line((bar_x0, top - 8, bar_x0, top + row_h * len(labels) - 8), fill=GRID, width=1)
    for i, item in enumerate(labels):
        y = top + i * row_h
        draw.text((x, y + 4), item.label, fill=TEXT_PRIMARY, font=font(15))
        length = max(2, round(bar_max * item.score))
        draw.rounded_rectangle((bar_x0, y, bar_x0 + length, y + 22), radius=4, fill=SERIES)
        # Square off the baseline end so only the data end is rounded.
        draw.rectangle((bar_x0, y, bar_x0 + min(4, length), y + 22), fill=SERIES)
        draw.text((bar_x0 + length + 8, y + 4), f"{item.score:.1%}", fill=TEXT_PRIMARY, font=font(14))
    return canvas


def text_panel(photo: Image.Image, title: str, blocks: List[tuple[str, str]]) -> Image.Image:
    canvas, draw, x = side_by_side(photo, title)
    y = PAD + 44
    width_chars = 42
    for heading, body in blocks:
        draw.text((x, y), heading, fill=TEXT_SECONDARY, font=font(13))
        y += 20
        for line in textwrap.wrap(body, width_chars):
            draw.text((x, y), line, fill=TEXT_PRIMARY, font=font(17))
            y += 24
        y += 14
    return canvas


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    kit = VisionToolkit(device="auto")
    photo = load_image(SAMPLE_URL)
    record = {"image": SAMPLE_URL}

    # Deliberately close labels, so the scores show what CLIP actually distinguishes.
    labels = ["two cats", "one cat", "three cats", "a dog", "an empty couch"]
    scores = kit.classify(photo, labels)
    bar_panel(photo, "Zero-shot classification", "CLIP ViT-B/32 · labels are free text", scores).save(
        OUT / "classify.png"
    )
    record["classify"] = [s.to_dict() for s in scores]

    detections = kit.detect(photo, ["a cat", "a remote control"], threshold=0.3)
    draw_detections(photo, detections, line_width=4).save(OUT / "detect.jpg", quality=90)
    record["detect"] = [d.to_dict() for d in detections]

    masks = kit.segment(photo, ["a cat", "a remote control", "a pink blanket"], threshold=0.4)
    draw_masks(photo, masks, alpha=0.55).save(OUT / "segment.jpg", quality=90)
    record["segment"] = [m.to_dict() for m in masks]

    caption = kit.caption(photo)
    questions = ["How many cats are there?", "What color is the couch?", "What are the cats lying on?"]
    answers = [(q, kit.ask(photo, q)) for q in questions]
    blocks = [("Caption (BLIP)", caption)] + [(f"Q: {q}", f"A: {a}") for q, a in answers]
    text_panel(photo, "Captioning & visual QA", blocks).save(OUT / "caption_vqa.png")
    record["caption"] = caption
    record["vqa"] = dict(answers)

    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()

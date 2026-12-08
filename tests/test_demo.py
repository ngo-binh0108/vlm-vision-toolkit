import numpy as np
import pytest

from vlmkit.demo import DemoHandlers
from vlmkit.types import BBox, Detection, Label, Mask


class StubKit:
    def classify(self, image, labels):
        return [Label(labels[0], 0.75), Label(labels[1], 0.25)]

    def detect(self, image, queries, threshold):
        return [Detection(queries[0], 0.9, BBox(1.2, 2.6, 30.4, 40))]

    def segment(self, image, prompts, threshold):
        mask = np.zeros((image.height, image.width), dtype=bool)
        mask[:, : image.width // 4] = True
        return [Mask(prompts[0], 0.8, mask)]

    def caption(self, image, prompt=None):
        return f"{prompt or ''} a red square".strip()

    def answers(self, image, question, top_k):
        return [Label("red", 0.9), Label("pink", 0.1)]


@pytest.fixture
def handlers():
    return DemoHandlers(StubKit())


def test_classify_returns_label_dict(handlers, rgb_image):
    assert handlers.classify(rgb_image, "cat, dog,") == {"cat": 0.75, "dog": 0.25}


def test_detect_returns_overlay_and_rows(handlers, rgb_image):
    overlay, rows = handlers.detect(rgb_image, "a car", 0.2)
    assert overlay.size == rgb_image.size
    assert rows == [["a car", 0.9, 1, 3, 30, 40]]


def test_segment_returns_overlay_and_coverage(handlers, rgb_image):
    overlay, rows = handlers.segment(rgb_image, "a red thing", 0.4)
    assert overlay.size == rgb_image.size
    assert rows == [["a red thing", 0.8, "25.0%"]]


def test_caption_and_vqa(handlers, rgb_image):
    assert handlers.caption(rgb_image, "  ") == "a red square"
    assert handlers.caption(rgb_image, "a photo of") == "a photo of a red square"
    assert handlers.vqa(rgb_image, "color?") == {"red": 0.9, "pink": 0.1}


def test_missing_image_is_a_friendly_error(handlers):
    with pytest.raises(ValueError, match="Upload an image"):
        handlers.classify(None, "a, b")


def test_build_demo_constructs_ui():
    pytest.importorskip("gradio")
    from vlmkit.demo import build_demo

    demo = build_demo(kit=StubKit())
    assert demo is not None

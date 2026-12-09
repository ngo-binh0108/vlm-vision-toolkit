import pytest

from vlmkit.tasks.detect import detect, non_max_suppression
from vlmkit.types import BBox, Detection
from vlmkit.visualize import draw_detections


def box(x0, y0, x1, y1):
    return {"xmin": x0, "ymin": y0, "xmax": x1, "ymax": y1}


def fake_owl(image, candidate_labels, threshold):
    return [
        {"label": "a car", "score": 0.80, "box": box(0, 0, 20, 20)},
        {"label": "a car", "score": 0.60, "box": box(1, 1, 21, 21)},  # duplicate
        {"label": "a person", "score": 0.55, "box": box(30, 10, 40, 40)},
        {"label": "a person", "score": 0.05, "box": box(0, 0, 5, 5)},  # below threshold
    ]


def test_detect_filters_and_suppresses(rgb_image):
    result = detect(fake_owl, rgb_image, ["a car", "a person"], threshold=0.1)
    assert [(d.label, d.score) for d in result] == [("a car", 0.80), ("a person", 0.55)]


def test_detect_without_nms_keeps_duplicates(rgb_image):
    result = detect(fake_owl, rgb_image, ["a car"], threshold=0.1, nms_iou=1.0)
    assert len(result) == 3


def test_detect_validates_input(rgb_image):
    with pytest.raises(ValueError):
        detect(fake_owl, rgb_image, ["  "])
    with pytest.raises(ValueError):
        detect(fake_owl, rgb_image, ["a car"], threshold=1.5)
    with pytest.raises(ValueError, match="nms_iou"):
        detect(fake_owl, rgb_image, ["a car"], nms_iou=1.5)
    with pytest.raises(ValueError, match="nms_iou"):
        detect(fake_owl, rgb_image, ["a car"], nms_iou=-0.1)


def test_nms_is_per_label():
    a = Detection("cat", 0.9, BBox(0, 0, 10, 10))
    b = Detection("dog", 0.8, BBox(0, 0, 10, 10))
    assert non_max_suppression([a, b], 0.5) == [a, b]


def test_draw_detections_returns_copy(rgb_image):
    dets = [Detection("a car", 0.9, BBox(5, 5, 30, 30))]
    out = draw_detections(rgb_image, dets)
    assert out is not rgb_image
    assert out.size == rgb_image.size
    assert out.tobytes() != rgb_image.tobytes()

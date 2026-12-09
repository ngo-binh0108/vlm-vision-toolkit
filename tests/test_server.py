import io

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from vlmkit.server import create_app  # noqa: E402
from vlmkit.types import BBox, Detection, Label  # noqa: E402


class StubKit:
    device = "cpu"

    def classify(self, image, labels, top_k=None):
        if len(labels) < 2:
            raise ValueError("need two labels")
        return [Label(labels[0], 0.7), Label(labels[1], 0.3)]

    def detect(self, image, queries, threshold=0.1, nms_iou=0.5):
        self.last_nms_iou = nms_iou
        return [Detection(queries[0], 0.9, BBox(1, 1, 5, 5))]

    def caption(self, image, prompt=None):
        return "a red square"

    def answers(self, image, question, top_k=3):
        return [Label("red", 0.9)]


@pytest.fixture
def kit():
    return StubKit()


@pytest.fixture
def client(kit):
    return TestClient(create_app(kit=kit))


@pytest.fixture
def png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(buf, format="PNG")
    return buf.getvalue()


def files(png_bytes):
    return {"image": ("x.png", png_bytes, "image/png")}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "device": "cpu"}


def test_classify(client, png_bytes):
    resp = client.post("/classify", files=files(png_bytes), data={"labels": "cat, dog"})
    assert resp.status_code == 200
    assert resp.json()["labels"][0] == {"label": "cat", "score": 0.7}


def test_classify_validation_error(client, png_bytes):
    resp = client.post("/classify", files=files(png_bytes), data={"labels": "cat"})
    assert resp.status_code == 422


def test_detect_reports_image_size(client, png_bytes):
    body = client.post("/detect", files=files(png_bytes), data={"queries": "a car"}).json()
    assert body["width"] == 16 and body["detections"][0]["label"] == "a car"


def test_detect_forwards_nms_iou(client, kit, png_bytes):
    client.post("/detect", files=files(png_bytes), data={"queries": "a car", "nms_iou": "1.0"})
    assert kit.last_nms_iou == 1.0


def test_caption_and_vqa(client, png_bytes):
    assert client.post("/caption", files=files(png_bytes)).json() == {"caption": "a red square"}
    body = client.post("/vqa", files=files(png_bytes), data={"question": "color?"}).json()
    assert body["answers"][0]["label"] == "red"


def test_bad_image_is_400(client):
    resp = client.post("/caption", files={"image": ("x.png", b"not an image", "image/png")})
    assert resp.status_code == 400

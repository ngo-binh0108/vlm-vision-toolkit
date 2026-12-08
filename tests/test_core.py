import io
import urllib.error

import pytest
from PIL import Image

from vlmkit.config import ToolkitConfig, resolve_device
from vlmkit import image_io
from vlmkit.image_io import load_image
from vlmkit.loader import PipelineLoader
from vlmkit.types import BBox


def test_load_image_from_path(image_file):
    image = load_image(image_file)
    assert image.mode == "RGB"
    assert image.size == (64, 48)


def test_load_image_from_bytes_converts_to_rgb():
    buf = io.BytesIO()
    Image.new("L", (10, 10), color=128).save(buf, format="PNG")
    image = load_image(buf.getvalue())
    assert image.mode == "RGB"


def test_load_image_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(str(tmp_path / "nope.jpg"))


def test_load_image_rejects_non_image_file(tmp_path):
    path = tmp_path / "notes.jpg"
    path.write_text("not an image")
    with pytest.raises(ValueError, match="Not a readable image"):
        load_image(str(path))


def test_load_image_rejects_non_image_bytes():
    with pytest.raises(ValueError, match="Not a readable image"):
        load_image(b"not an image")


def test_load_image_reports_failed_download(monkeypatch):
    def refuse(request, timeout):
        raise urllib.error.URLError("name resolution failed")

    monkeypatch.setattr(image_io.urllib.request, "urlopen", refuse)
    with pytest.raises(OSError, match="Could not download https://example.invalid/a.jpg"):
        load_image("https://example.invalid/a.jpg")


def test_load_image_rejects_unknown_type():
    with pytest.raises(TypeError):
        load_image(123)  # type: ignore[arg-type]


def test_resolve_device_explicit_and_invalid():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda:1") == "cuda:1"
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_config_model_lookup():
    cfg = ToolkitConfig()
    assert "clip" in cfg.model_for("zero-shot-image-classification")
    with pytest.raises(KeyError):
        cfg.model_for("unknown-task")


def test_bbox_iou():
    a = BBox(0, 0, 10, 10)
    b = BBox(5, 5, 15, 15)
    assert a.iou(a) == pytest.approx(1.0)
    assert a.iou(b) == pytest.approx(25 / 175)
    assert a.iou(BBox(20, 20, 30, 30)) == 0.0


def test_loader_caches_pipelines():
    calls = []

    def factory(task, model, device):
        calls.append((task, model, device))
        return object()

    loader = PipelineLoader(device="cpu", factory=factory)
    first = loader.get("t", "m")
    assert loader.get("t", "m") is first
    assert calls == [("t", "m", "cpu")]
    assert loader.loaded() == (("t", "m"),)

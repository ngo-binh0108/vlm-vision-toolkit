import json

import numpy as np
import pytest

from vlmkit import config
from vlmkit.cli import build_parser, run
from vlmkit.tasks.segment import segment
from vlmkit.toolkit import VisionToolkit
from vlmkit.types import Mask
from vlmkit.visualize import draw_masks


def fake_clipseg(image, prompts):
    """Left half matches the first prompt strongly, nothing matches the second."""
    h, w = image.height, image.width
    probs = np.zeros((len(prompts), h, w), dtype=np.float32)
    probs[0, :, : w // 2] = 0.9
    probs[0, :, w // 2 :] = 0.1
    if len(prompts) > 1:
        probs[1] = 0.2
    return probs


def test_segment_thresholds_masks(rgb_image):
    masks = segment(fake_clipseg, rgb_image, ["a red thing", " the sky "])
    assert [m.label for m in masks] == ["a red thing", "the sky"]
    assert masks[0].mask.shape == (48, 64)
    assert masks[0].coverage == pytest.approx(0.5)
    assert masks[0].score == pytest.approx(0.9)
    assert masks[1].coverage == 0.0  # kept, but empty


def test_segment_validates_input(rgb_image):
    with pytest.raises(ValueError):
        segment(fake_clipseg, rgb_image, ["  "])
    with pytest.raises(ValueError):
        segment(fake_clipseg, rgb_image, ["x"], threshold=1.0)


def test_segment_rejects_wrong_backend_shape(rgb_image):
    with pytest.raises(RuntimeError):
        segment(lambda img, p: np.zeros((1, 2, 2)), rgb_image, ["x"])


def test_mask_to_dict(rgb_image):
    m = Mask("x", 0.8, np.array([[True, False], [False, False]]))
    assert m.to_dict() == {"label": "x", "score": 0.8, "coverage": 0.25}


def test_draw_masks_tints_only_masked_pixels(rgb_image):
    mask = np.zeros((48, 64), dtype=bool)
    mask[:, :10] = True
    out = draw_masks(rgb_image, [Mask("x", 0.9, mask)], show_labels=False)
    assert out.getpixel((60, 40)) == rgb_image.getpixel((60, 40))
    assert out.getpixel((2, 2)) != rgb_image.getpixel((2, 2))
    with pytest.raises(ValueError):
        draw_masks(rgb_image, [Mask("x", 0.9, np.zeros((2, 2), bool))])


def test_toolkit_segment_uses_clipseg_model(fake_factory_cls, rgb_image):
    factory = fake_factory_cls({config.TASK_SEGMENT: fake_clipseg})
    kit = VisionToolkit(device="cpu", factory=factory)
    masks = kit.segment(rgb_image, ["a red thing"])
    assert masks[0].coverage == pytest.approx(0.5)
    assert factory.created == [
        (config.TASK_SEGMENT, "CIDAS/clipseg-rd64-refined", "cpu")
    ]


def test_cli_segment_json_and_overlay(fake_factory_cls, image_file, tmp_path, capsys):
    kit = VisionToolkit(device="cpu", factory=fake_factory_cls({config.TASK_SEGMENT: fake_clipseg}))
    target = tmp_path / "overlay.png"
    args = build_parser().parse_args(
        ["segment", image_file, "--prompts", "a red thing", "--json", "--output", str(target)]
    )
    assert run(args, kit=kit) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["coverage"] == pytest.approx(0.5)
    assert target.is_file()


def test_server_segment_endpoint(fake_factory_cls, image_file):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from vlmkit.server import create_app

    kit = VisionToolkit(device="cpu", factory=fake_factory_cls({config.TASK_SEGMENT: fake_clipseg}))
    client = TestClient(create_app(kit=kit))
    with open(image_file, "rb") as fh:
        resp = client.post(
            "/segment",
            files={"image": ("x.png", fh.read(), "image/png")},
            data={"prompts": "a red thing", "include_masks": "true"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["masks"][0]["coverage"] == pytest.approx(0.5)
    assert body["masks"][0]["mask_png"]

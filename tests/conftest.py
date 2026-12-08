"""Shared fixtures: synthetic images and a fake pipeline factory (no downloads)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import pytest
from PIL import Image


@pytest.fixture
def rgb_image() -> Image.Image:
    return Image.new("RGB", (64, 48), color=(200, 30, 30))


@pytest.fixture
def image_file(tmp_path, rgb_image) -> str:
    path = tmp_path / "sample.png"
    rgb_image.save(path)
    return str(path)


class FakeFactory:
    """Records pipeline construction and returns scripted callables."""

    def __init__(self, handlers: Dict[str, Callable[..., Any]]):
        self.handlers = handlers
        self.created: List[Tuple[str, str, str]] = []

    def __call__(self, task: str, model: str, device: str) -> Callable[..., Any]:
        self.created.append((task, model, device))
        return self.handlers[task]


@pytest.fixture
def fake_factory_cls():
    return FakeFactory

"""Load images from the sources users actually have: paths, URLs, bytes, PIL."""

from __future__ import annotations

import io
import os
import urllib.request
from typing import Union

from PIL import Image

ImageSource = Union[str, "os.PathLike[str]", bytes, Image.Image]

_USER_AGENT = "vlm-vision-toolkit/0.1"
_URL_TIMEOUT_S = 30


def _is_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=_URL_TIMEOUT_S) as response:
        return response.read()


def load_image(source: ImageSource) -> Image.Image:
    """Return ``source`` as an RGB :class:`PIL.Image.Image`.

    Accepts a filesystem path, an ``http(s)`` URL, raw encoded bytes, or an
    existing PIL image (converted to RGB, never modified in place).
    """
    if isinstance(source, Image.Image):
        image = source
    elif isinstance(source, (bytes, bytearray)):
        image = Image.open(io.BytesIO(source))
    elif isinstance(source, (str, os.PathLike)):
        text = os.fspath(source)
        if _is_url(text):
            image = Image.open(io.BytesIO(_fetch(text)))
        else:
            if not os.path.isfile(text):
                raise FileNotFoundError(f"Image not found: {text}")
            image = Image.open(text)
    else:
        raise TypeError(f"Unsupported image source type: {type(source).__name__}")

    image.load()
    return image if image.mode == "RGB" else image.convert("RGB")

"""Load images from the sources users actually have: paths, URLs, bytes, PIL."""

from __future__ import annotations

import io
import os
import urllib.error
import urllib.request
from typing import Union

from PIL import Image, UnidentifiedImageError

ImageSource = Union[str, "os.PathLike[str]", bytes, Image.Image]

_USER_AGENT = "vlm-vision-toolkit/0.1"
_URL_TIMEOUT_S = 30


def _is_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=_URL_TIMEOUT_S) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        raise OSError(f"Could not download {url}: HTTP {exc.code} {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise OSError(f"Could not download {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise OSError(f"Could not download {url}: timed out after {_URL_TIMEOUT_S}s") from exc


def _open(data: "io.BytesIO | str", name: str) -> Image.Image:
    try:
        return Image.open(data)
    except UnidentifiedImageError:
        raise ValueError(f"Not a readable image: {name}") from None


def load_image(source: ImageSource) -> Image.Image:
    """Return ``source`` as an RGB :class:`PIL.Image.Image`.

    Accepts a filesystem path, an ``http(s)`` URL, raw encoded bytes, or an
    existing PIL image (converted to RGB, never modified in place).

    Raises :class:`FileNotFoundError` for a missing path, :class:`ValueError`
    for data that is not an image, and :class:`OSError` when a URL cannot be
    downloaded.
    """
    if isinstance(source, Image.Image):
        image = source
    elif isinstance(source, (bytes, bytearray)):
        image = _open(io.BytesIO(source), "<bytes>")
    elif isinstance(source, (str, os.PathLike)):
        text = os.fspath(source)
        if _is_url(text):
            image = _open(io.BytesIO(_fetch(text)), text)
        else:
            if not os.path.isfile(text):
                raise FileNotFoundError(f"Image not found: {text}")
            image = _open(text, text)
    else:
        raise TypeError(f"Unsupported image source type: {type(source).__name__}")

    image.load()
    return image if image.mode == "RGB" else image.convert("RGB")

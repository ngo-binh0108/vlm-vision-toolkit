"""Image captioning with generative VLMs such as BLIP."""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..image_io import ImageSource, load_image


def caption(
    pipe: Any,
    image: ImageSource,
    *,
    prompt: Optional[str] = None,
    max_new_tokens: int = 40,
) -> str:
    """Describe ``image`` in one sentence.

    ``prompt`` enables conditional captioning: the model continues the given
    text (for example ``"a photograph of"``), which steers style and focus.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    kwargs: Dict[str, Any] = {"generate_kwargs": {"max_new_tokens": max_new_tokens}}
    if prompt:
        kwargs["prompt"] = prompt
    raw = pipe(load_image(image), **kwargs)
    if isinstance(raw, list):
        raw = raw[0] if raw else {}
    text = str(raw.get("generated_text", "")).strip()
    return text

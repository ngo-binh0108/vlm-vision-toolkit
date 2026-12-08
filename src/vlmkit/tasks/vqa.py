"""Visual question answering: ask a question about an image in plain text."""

from __future__ import annotations

from typing import Any, List

from ..image_io import ImageSource, load_image
from ..types import Label


def answer(
    pipe: Any,
    image: ImageSource,
    question: str,
    *,
    top_k: int = 3,
) -> List[Label]:
    """Return candidate answers to ``question``, most likely first."""
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")
    if top_k < 1:
        raise ValueError("top_k must be positive")

    raw = pipe(image=load_image(image), question=question, top_k=top_k)
    if isinstance(raw, dict):
        raw = [raw]
    answers = [Label(label=str(r["answer"]), score=float(r["score"])) for r in raw]
    answers.sort(key=lambda a: a.score, reverse=True)
    return answers[:top_k]

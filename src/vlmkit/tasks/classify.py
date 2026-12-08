"""Zero-shot image classification with CLIP-style contrastive models."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

from ..image_io import ImageSource, load_image
from ..types import Label

DEFAULT_TEMPLATE = "a photo of {}."


def _clean_labels(labels: Sequence[str]) -> List[str]:
    cleaned = []
    seen = set()
    for raw in labels:
        label = raw.strip()
        if label and label not in seen:
            seen.add(label)
            cleaned.append(label)
    if len(cleaned) < 2:
        raise ValueError("Zero-shot classification needs at least two distinct labels")
    return cleaned


def classify(
    pipe: Any,
    image: ImageSource,
    labels: Sequence[str],
    *,
    template: str = DEFAULT_TEMPLATE,
    top_k: Optional[int] = None,
) -> List[Label]:
    """Score ``image`` against free-text ``labels``; highest score first.

    CLIP compares the image embedding with the embedding of each prompt,
    so wrapping labels in a template such as ``"a photo of {}."`` usually
    improves accuracy over bare words. Scores are softmax-normalised over
    the given labels and sum to 1.
    """
    if "{}" not in template:
        raise ValueError("template must contain '{}' where the label goes")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be positive")
    candidates = _clean_labels(labels)
    raw = pipe(
        load_image(image),
        candidate_labels=candidates,
        hypothesis_template=template,
    )
    results = sorted(
        (Label(label=str(r["label"]), score=float(r["score"])) for r in raw),
        key=lambda item: item.score,
        reverse=True,
    )
    return results if top_k is None else results[:top_k]

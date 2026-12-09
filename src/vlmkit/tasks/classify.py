"""Zero-shot image classification with CLIP-style contrastive models."""

from __future__ import annotations

from string import Formatter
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


def _validate_template(template: str) -> None:
    """Ensure ``template`` has exactly one unnamed ``{}`` slot for the label.

    CLIP fills the template with one positional argument
    (``template.format(label)``). No slot drops the label; a second ``{}``
    or a named/numbered field raises deep inside transformers. Catch both
    here with a clear message.
    """
    fields = [name for _, name, _, _ in Formatter().parse(template) if name is not None]
    if fields != [""]:
        raise ValueError(
            "template must contain exactly one '{}' where the label goes"
        )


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
    _validate_template(template)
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
    return results[:top_k] if top_k else results

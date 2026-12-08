"""Lazy, cached construction of Hugging Face inference pipelines."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Optional, Tuple

from .config import TASK_CAPTION, TASK_SEGMENT, TASK_VQA, resolve_device

# (task, model, device) -> pipeline object
PipelineFactory = Callable[[str, str, str], Any]


def default_factory(task: str, model: str, device: str) -> Any:
    """Build a ``transformers.pipeline``; imported lazily so tests need no torch.

    Tasks without a stable transformers pipeline get a small callable
    backend with the same "call it with an image" shape: segmentation has
    no pipeline at all, and transformers 5 removed the captioning and VQA
    pipelines.
    """
    if task == TASK_SEGMENT:
        from .backends.clipseg import CLIPSegRunner

        return CLIPSegRunner(model, device)
    if task == TASK_CAPTION:
        from .backends.captioner import CaptionRunner

        return CaptionRunner(model, device)
    if task == TASK_VQA:
        from .backends.vqa import VQARunner

        return VQARunner(model, device)
    try:
        from transformers import pipeline
    except ImportError as exc:  # pragma: no cover - exercised only without extras
        raise ImportError(
            "transformers is required to run models. "
            'Install with: pip install "vlm-vision-toolkit[models]"'
        ) from exc
    return pipeline(task, model=model, device=device)


class PipelineLoader:
    """Creates each (task, model) pipeline once and reuses it.

    Model weights are large, so loading is deferred until the first call
    that needs them, and guarded by a lock so concurrent server requests do
    not load the same model twice.
    """

    def __init__(self, device: str = "auto", factory: Optional[PipelineFactory] = None):
        self.device = resolve_device(device)
        self._factory = factory or default_factory
        self._cache: Dict[Tuple[str, str], Any] = {}
        self._lock = threading.Lock()

    def get(self, task: str, model: str) -> Any:
        key = (task, model)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        with self._lock:
            if key not in self._cache:
                self._cache[key] = self._factory(task, model, self.device)
            return self._cache[key]

    def loaded(self) -> Tuple[Tuple[str, str], ...]:
        """The (task, model) pairs loaded so far."""
        return tuple(self._cache)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

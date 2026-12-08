"""Runtime configuration: default checkpoints and device selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

# Task keys. The first two are transformers pipeline names; the others are
# served by the small backends in vlmkit.backends (see loader.default_factory).
TASK_CLASSIFY = "zero-shot-image-classification"
TASK_DETECT = "zero-shot-object-detection"
TASK_CAPTION = "image-to-text"
TASK_VQA = "visual-question-answering"
TASK_SEGMENT = "text-guided-segmentation"

DEFAULT_MODELS: Dict[str, str] = {
    TASK_CLASSIFY: "openai/clip-vit-base-patch32",
    TASK_DETECT: "google/owlv2-base-patch16-ensemble",
    TASK_CAPTION: "Salesforce/blip-image-captioning-base",
    TASK_VQA: "dandelin/vilt-b32-finetuned-vqa",
    TASK_SEGMENT: "CIDAS/clipseg-rd64-refined",
}

VALID_DEVICES = ("auto", "cpu", "cuda", "mps")


def resolve_device(device: str = "auto") -> str:
    """Turn ``"auto"`` into the best available backend.

    Explicit values are validated and returned unchanged. ``torch`` is only
    imported when auto-detection is requested, so the rest of the package
    stays importable without it.
    """
    device = device.lower()
    if device.startswith("cuda:"):
        return device
    if device not in VALID_DEVICES:
        raise ValueError(f"Unknown device {device!r}; expected one of {VALID_DEVICES}")
    if device != "auto":
        return device
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class ToolkitConfig:
    """Settings shared by every task in a :class:`~vlmkit.toolkit.VisionToolkit`."""

    device: str = "auto"
    models: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODELS))

    def model_for(self, task: str) -> str:
        try:
            return self.models[task]
        except KeyError:
            raise KeyError(f"No model configured for task {task!r}") from None

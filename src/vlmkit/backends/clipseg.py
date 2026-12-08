"""CLIPSeg backend: one probability map per text prompt."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image


class CLIPSegRunner:
    """Callable wrapper around ``CLIPSegForImageSegmentation``.

    ``runner(image, prompts)`` returns a float array of shape
    ``(len(prompts), height, width)`` with per-pixel probabilities, resized
    from CLIPSeg's 352x352 output back to the input resolution.
    """

    def __init__(self, model_id: str, device: str = "cpu"):
        import torch  # noqa: F401  (fail early with a clear error if missing)
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

        self.device = device
        self.processor = CLIPSegProcessor.from_pretrained(model_id)
        self.model = CLIPSegForImageSegmentation.from_pretrained(model_id).to(device).eval()

    def __call__(self, image: Image.Image, prompts: Sequence[str]) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        prompts = list(prompts)
        inputs = self.processor(
            text=prompts,
            images=[image] * len(prompts),
            padding=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        if logits.ndim == 2:  # a single prompt drops the batch dimension
            logits = logits.unsqueeze(0)
        probs = torch.sigmoid(logits).unsqueeze(1)
        probs = F.interpolate(
            probs, size=(image.height, image.width), mode="bilinear", align_corners=False
        )
        return probs[:, 0].float().cpu().numpy()

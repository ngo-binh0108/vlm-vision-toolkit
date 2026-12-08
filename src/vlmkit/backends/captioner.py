"""Captioning backend for image-to-text models such as BLIP.

transformers 5 removed the ``image-to-text`` pipeline, and its replacement
(``image-text-to-text``) insists on a text prompt. Calling the model
directly works the same on transformers 4 and 5.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from PIL import Image


def _auto_model_class():
    try:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText
    except ImportError:  # transformers < 4.46
        from transformers import AutoModelForVision2Seq

        return AutoModelForVision2Seq


class CaptionRunner:
    """``runner(image, prompt=None, generate_kwargs=None)`` -> ``[{"generated_text": str}]``."""

    def __init__(self, model_id: str, device: str = "cpu"):
        from transformers import AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = _auto_model_class().from_pretrained(model_id).to(device).eval()

    def __call__(
        self,
        image: Image.Image,
        prompt: Optional[str] = None,
        generate_kwargs: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, str]]:
        import torch

        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(**inputs, **(generate_kwargs or {}))
        text = self.processor.batch_decode(output, skip_special_tokens=True)[0]
        return [{"generated_text": text}]

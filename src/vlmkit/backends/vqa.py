"""Visual question answering backend for classifier-style VQA models (ViLT).

transformers 5 removed the ``visual-question-answering`` pipeline; this
reproduces it: score every answer in the model's vocabulary and keep the
best ``top_k``.
"""

from __future__ import annotations

from typing import Dict, List, Union

from PIL import Image


class VQARunner:
    """``runner(image=..., question=..., top_k=...)`` -> ``[{"answer", "score"}]``."""

    def __init__(self, model_id: str, device: str = "cpu"):
        from transformers import AutoModelForVisualQuestionAnswering, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForVisualQuestionAnswering.from_pretrained(model_id).to(device).eval()

    def __call__(
        self, image: Image.Image, question: str, top_k: int = 3
    ) -> List[Dict[str, Union[str, float]]]:
        import torch

        inputs = self.processor(images=image, text=question, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
        # ViLT is trained with a multi-label (sigmoid) objective, as in the old pipeline.
        probs = torch.sigmoid(logits)
        scores, ids = probs.topk(min(top_k, probs.numel()))
        id2label = self.model.config.id2label
        return [
            {"answer": id2label[int(i)], "score": float(s)} for s, i in zip(scores.tolist(), ids.tolist())
        ]

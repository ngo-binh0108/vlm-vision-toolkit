"""High-level facade bundling every task behind one object."""

from __future__ import annotations

from typing import List, Optional, Sequence

from . import config
from .config import ToolkitConfig
from .image_io import ImageSource
from .loader import PipelineFactory, PipelineLoader
from .tasks import answer, caption, classify, detect, segment
from .types import Detection, Label, Mask


class VisionToolkit:
    """Zero-shot vision tasks on top of pretrained VLMs.

    Each model is downloaded and loaded the first time its task is used,
    then kept in memory for later calls.

    >>> kit = VisionToolkit()
    >>> kit.classify("cat.jpg", ["a cat", "a dog"])[0].label
    'a cat'
    """

    def __init__(
        self,
        device: str = "auto",
        *,
        models: Optional[dict] = None,
        factory: Optional[PipelineFactory] = None,
    ):
        self.config = ToolkitConfig(device=device)
        if models:
            self.config.models.update(models)
        self.loader = PipelineLoader(device=device, factory=factory)

    @property
    def device(self) -> str:
        return self.loader.device

    def _pipe(self, task: str, model: Optional[str]):
        return self.loader.get(task, model or self.config.model_for(task))

    def classify(
        self,
        image: ImageSource,
        labels: Sequence[str],
        *,
        template: str = "a photo of {}.",
        top_k: Optional[int] = None,
        model: Optional[str] = None,
    ) -> List[Label]:
        pipe = self._pipe(config.TASK_CLASSIFY, model)
        return classify(pipe, image, labels, template=template, top_k=top_k)

    def detect(
        self,
        image: ImageSource,
        queries: Sequence[str],
        *,
        threshold: float = 0.1,
        nms_iou: float = 0.5,
        model: Optional[str] = None,
    ) -> List[Detection]:
        pipe = self._pipe(config.TASK_DETECT, model)
        return detect(pipe, image, queries, threshold=threshold, nms_iou=nms_iou)

    def segment(
        self,
        image: ImageSource,
        prompts: Sequence[str],
        *,
        threshold: float = 0.4,
        model: Optional[str] = None,
    ) -> List[Mask]:
        pipe = self._pipe(config.TASK_SEGMENT, model)
        return segment(pipe, image, prompts, threshold=threshold)

    def caption(
        self,
        image: ImageSource,
        *,
        prompt: Optional[str] = None,
        max_new_tokens: int = 40,
        model: Optional[str] = None,
    ) -> str:
        pipe = self._pipe(config.TASK_CAPTION, model)
        return caption(pipe, image, prompt=prompt, max_new_tokens=max_new_tokens)

    def ask(
        self,
        image: ImageSource,
        question: str,
        *,
        top_k: int = 1,
        model: Optional[str] = None,
    ) -> str:
        """Answer ``question`` with the single most likely answer."""
        return self.answers(image, question, top_k=top_k, model=model)[0].label

    def answers(
        self,
        image: ImageSource,
        question: str,
        *,
        top_k: int = 3,
        model: Optional[str] = None,
    ) -> List[Label]:
        pipe = self._pipe(config.TASK_VQA, model)
        return answer(pipe, image, question, top_k=top_k)

"""Interactive Gradio demo: every task in a browser tab.

Run with ``vlmkit demo`` (or ``python -m vlmkit demo``) after
``pip install "vlm-vision-toolkit[models,demo]"``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from .visualize import draw_detections, draw_masks

SAMPLE_IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"


def _split(csv: str) -> List[str]:
    return [item.strip() for item in (csv or "").split(",") if item.strip()]


def _require_image(image: Optional[Image.Image]) -> Image.Image:
    if image is None:
        raise ValueError("Upload an image first.")
    return image


class DemoHandlers:
    """UI-independent callbacks, one per tab. Kept free of gradio for testing."""

    def __init__(self, kit: Any):
        self.kit = kit

    def classify(self, image: Optional[Image.Image], labels: str) -> Dict[str, float]:
        results = self.kit.classify(_require_image(image), _split(labels))
        return {r.label: r.score for r in results}

    def detect(
        self, image: Optional[Image.Image], queries: str, threshold: float
    ) -> Tuple[Image.Image, List[List[Any]]]:
        image = _require_image(image)
        detections = self.kit.detect(image, _split(queries), threshold=threshold)
        rows = [
            [d.label, round(d.score, 3), *[round(v) for v in d.box.as_tuple()]] for d in detections
        ]
        return draw_detections(image, detections), rows

    def segment(
        self, image: Optional[Image.Image], prompts: str, threshold: float
    ) -> Tuple[Image.Image, List[List[Any]]]:
        image = _require_image(image)
        masks = self.kit.segment(image, _split(prompts), threshold=threshold)
        rows = [[m.label, round(m.score, 3), f"{m.coverage:.1%}"] for m in masks]
        return draw_masks(image, masks), rows

    def caption(self, image: Optional[Image.Image], prompt: str) -> str:
        return self.kit.caption(_require_image(image), prompt=prompt.strip() or None)

    def vqa(self, image: Optional[Image.Image], question: str) -> Dict[str, float]:
        answers = self.kit.answers(_require_image(image), question, top_k=5)
        return {a.label: a.score for a in answers}


def _guard(fn):
    """Show ValueErrors as friendly gradio errors instead of stack traces."""
    import gradio as gr

    def wrapper(*args):
        try:
            return fn(*args)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

    return wrapper


def build_demo(kit: Optional[Any] = None):
    """Build the ``gradio.Blocks`` app (not launched)."""
    try:
        import gradio as gr
    except ImportError as exc:  # pragma: no cover - exercised only without extras
        raise ImportError('The demo needs gradio: pip install "vlm-vision-toolkit[demo]"') from exc

    if kit is None:
        from .toolkit import VisionToolkit

        kit = VisionToolkit()
    h = DemoHandlers(kit)

    with gr.Blocks(title="VLM Vision Toolkit") as demo:
        gr.Markdown(
            "# VLM Vision Toolkit\n"
            "Zero-shot computer vision with pretrained vision-language models. "
            "Describe what you want in text: no training needed. "
            "Models download on first use of each tab."
        )

        with gr.Tab("Classify"):
            with gr.Row():
                img = gr.Image(type="pil", label="Image")
                with gr.Column():
                    labels = gr.Textbox(label="Labels (comma-separated)", value="cats, dogs, a car")
                    btn = gr.Button("Classify", variant="primary")
                    out = gr.Label(label="Scores", num_top_classes=5)
            btn.click(_guard(h.classify), [img, labels], out)

        with gr.Tab("Detect"):
            with gr.Row():
                img = gr.Image(type="pil", label="Image")
                with gr.Column():
                    queries = gr.Textbox(label="Queries (comma-separated)", value="a cat, a remote control")
                    thr = gr.Slider(0.0, 1.0, value=0.2, step=0.01, label="Score threshold")
                    btn = gr.Button("Detect", variant="primary")
            with gr.Row():
                out_img = gr.Image(type="pil", label="Detections")
                out_tbl = gr.Dataframe(headers=["label", "score", "xmin", "ymin", "xmax", "ymax"])
            btn.click(_guard(h.detect), [img, queries, thr], [out_img, out_tbl])

        with gr.Tab("Segment"):
            with gr.Row():
                img = gr.Image(type="pil", label="Image")
                with gr.Column():
                    prompts = gr.Textbox(label="Prompts (comma-separated)", value="a cat, a pink blanket")
                    thr = gr.Slider(0.05, 0.95, value=0.4, step=0.01, label="Mask threshold")
                    btn = gr.Button("Segment", variant="primary")
            with gr.Row():
                out_img = gr.Image(type="pil", label="Masks")
                out_tbl = gr.Dataframe(headers=["label", "peak score", "coverage"])
            btn.click(_guard(h.segment), [img, prompts, thr], [out_img, out_tbl])

        with gr.Tab("Caption"):
            with gr.Row():
                img = gr.Image(type="pil", label="Image")
                with gr.Column():
                    prompt = gr.Textbox(label="Optional prefix", placeholder="a photograph of")
                    btn = gr.Button("Caption", variant="primary")
                    out = gr.Textbox(label="Caption")
            btn.click(_guard(h.caption), [img, prompt], out)

        with gr.Tab("Ask (VQA)"):
            with gr.Row():
                img = gr.Image(type="pil", label="Image")
                with gr.Column():
                    question = gr.Textbox(label="Question", value="How many cats are there?")
                    btn = gr.Button("Ask", variant="primary")
                    out = gr.Label(label="Answers", num_top_classes=5)
            btn.click(_guard(h.vqa), [img, question], out)

    return demo


def launch(host: str = "127.0.0.1", port: int = 7860, share: bool = False, device: str = "auto") -> None:
    from .toolkit import VisionToolkit

    build_demo(VisionToolkit(device=device)).launch(server_name=host, server_port=port, share=share)

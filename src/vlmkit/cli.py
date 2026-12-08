"""`vlmkit` command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, List, Optional, Sequence

from . import __version__


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("image", help="image path or http(s) URL")
    parser.add_argument("--model", help="Hugging Face model id to use instead of the default")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N or mps")
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vlmkit",
        description="Zero-shot computer vision with pretrained vision-language models.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("classify", help="rank an image against text labels (CLIP)")
    _add_common(p)
    p.add_argument("--labels", nargs="+", required=True, help="candidate labels")
    p.add_argument("--template", default="a photo of {}.", help="prompt template with {}")
    p.add_argument("--top-k", type=int, default=None)

    p = sub.add_parser("detect", help="find objects described by text (OWLv2)")
    _add_common(p)
    p.add_argument("--queries", nargs="+", required=True, help="text queries")
    p.add_argument("--threshold", type=float, default=0.1)
    p.add_argument("--nms-iou", type=float, default=0.5)
    p.add_argument("--output", help="save an annotated copy of the image here")

    p = sub.add_parser("segment", help="pixel masks for text prompts (CLIPSeg)")
    _add_common(p)
    p.add_argument("--prompts", nargs="+", required=True, help="text prompts")
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument("--output", help="save a mask overlay of the image here")

    p = sub.add_parser("caption", help="describe an image (BLIP)")
    _add_common(p)
    p.add_argument("--prompt", help="conditional caption prefix, e.g. 'a photo of'")
    p.add_argument("--max-new-tokens", type=int, default=40)

    p = sub.add_parser("vqa", help="answer a question about an image (ViLT)")
    _add_common(p)
    p.add_argument("--question", "-q", required=True)
    p.add_argument("--top-k", type=int, default=3)

    p = sub.add_parser("serve", help="start the REST API server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="auto")

    p = sub.add_parser("demo", help="launch the interactive Gradio web demo")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    p.add_argument("--device", default="auto")

    return parser


def _emit(payload: Any, as_json: bool, lines: List[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print("\n".join(lines))


def run(args: argparse.Namespace, kit: Optional[Any] = None) -> int:
    if args.command == "serve":
        from .server import serve

        serve(host=args.host, port=args.port, device=args.device)
        return 0

    if args.command == "demo":
        from .demo import launch

        launch(host=args.host, port=args.port, share=args.share, device=args.device)
        return 0

    if kit is None:
        from .toolkit import VisionToolkit

        kit = VisionToolkit(device=args.device)

    if args.command == "classify":
        labels = kit.classify(
            args.image, args.labels, template=args.template, top_k=args.top_k, model=args.model
        )
        _emit(
            [l.to_dict() for l in labels],
            args.json,
            [f"{l.score:6.2%}  {l.label}" for l in labels],
        )
    elif args.command == "detect":
        detections = kit.detect(
            args.image,
            args.queries,
            threshold=args.threshold,
            nms_iou=args.nms_iou,
            model=args.model,
        )
        if args.output:
            from .image_io import load_image
            from .visualize import draw_detections

            draw_detections(load_image(args.image), detections).save(args.output)
        lines = [
            f"{d.score:5.2f}  {d.label:<20} "
            f"({d.box.xmin:.0f}, {d.box.ymin:.0f}, {d.box.xmax:.0f}, {d.box.ymax:.0f})"
            for d in detections
        ] or ["no detections above threshold"]
        _emit([d.to_dict() for d in detections], args.json, lines)
    elif args.command == "segment":
        masks = kit.segment(args.image, args.prompts, threshold=args.threshold, model=args.model)
        if args.output:
            from .image_io import load_image
            from .visualize import draw_masks

            draw_masks(load_image(args.image), masks).save(args.output)
        _emit(
            [m.to_dict() for m in masks],
            args.json,
            [f"{m.coverage:6.1%} of image  peak {m.score:.2f}  {m.label}" for m in masks],
        )
    elif args.command == "caption":
        text = kit.caption(
            args.image, prompt=args.prompt, max_new_tokens=args.max_new_tokens, model=args.model
        )
        _emit({"caption": text}, args.json, [text])
    elif args.command == "vqa":
        answers = kit.answers(args.image, args.question, top_k=args.top_k, model=args.model)
        _emit(
            [a.to_dict() for a in answers],
            args.json,
            [f"{a.score:6.2%}  {a.label}" for a in answers],
        )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

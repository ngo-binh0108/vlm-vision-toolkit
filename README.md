# VLM Vision Toolkit

[![CI](https://github.com/ngo-binh0108/vlm-vision-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/ngo-binh0108/vlm-vision-toolkit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12%20%7C%203.13-blue)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20transformers-4.44%2B%20%7C%205.x-yellow)
![Inference only](https://img.shields.io/badge/training-none%20(inference%20only)-success)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Zero-shot computer vision built on **pretrained vision-language models (VLMs)**.
There is no training and no fine-tuning: you describe what you want in plain text,
and the model does the rest at inference time.

![Architecture](docs/images/architecture.svg)

| Task | Default model | Input → output |
| --- | --- | --- |
| [Classify](#zero-shot-classification) | `openai/clip-vit-base-patch32` | image + any text labels → scores |
| [Detect](#open-vocabulary-detection) | `google/owlv2-base-patch16-ensemble` | image + text queries → boxes |
| [Segment](#text-guided-segmentation) | `CIDAS/clipseg-rd64-refined` | image + text prompts → pixel masks |
| [Caption](#captioning-and-visual-question-answering) | `Salesforce/blip-image-captioning-base` | image → sentence |
| [Ask (VQA)](#captioning-and-visual-question-answering) | `dandelin/vilt-b32-finetuned-vqa` | image + question → answers |

Models download from the Hugging Face Hub the first time each task runs and stay
cached in memory. Any compatible checkpoint can be swapped in with `--model`.

## What it looks like

All images below are real outputs on the same photo
([COCO val2017 #39769](http://images.cocodataset.org/val2017/000000039769.jpg)),
produced by [`scripts/make_readme_images.py`](scripts/make_readme_images.py) on a CPU.

### Zero-shot classification

CLIP compares the image with each text label and turns the similarities into
probabilities. The labels are anything you type, so there is no fixed class list.

![Zero-shot classification](docs/images/classify.png)

### Open-vocabulary detection

OWLv2 finds every region that matches a text query and returns a box and a score.
Duplicate boxes for the same object are removed with per-label non-max suppression.

![Open-vocabulary detection](docs/images/detect.jpg)

### Text-guided segmentation

CLIPSeg returns a per-pixel mask for each prompt. Masks suit shapes that boxes
describe badly, such as a blanket, the sky or a road.

![Text-guided segmentation](docs/images/segment.jpg)

| Prompt | Peak score | Image coverage |
| --- | --- | --- |
| a cat | 0.96 | 40.3% |
| a remote control | 0.95 | 1.5% |
| a pink blanket | 0.83 | 43.4% |

### Captioning and visual question answering

BLIP writes a caption. ViLT answers short questions about the image.
Mistakes are shown as they came out: the cats are on a couch, not a bed.

![Captioning and VQA](docs/images/caption_vqa.png)

## Installation

```bash
git clone https://github.com/ngo-binh0108/vlm-vision-toolkit.git
cd vlm-vision-toolkit
pip install -e ".[models]"               # core + torch / transformers
pip install -e ".[models,server]"        # + REST API
pip install -e ".[models,demo]"          # + Gradio web demo
```

Works with transformers 4.44+ and 5.x. Runs on CPU; uses CUDA or Apple MPS automatically when available.

## Web demo

```bash
vlmkit demo            # open http://127.0.0.1:7860
vlmkit demo --share    # temporary public link
```

The demo has one tab per task: upload an image, type labels, queries or a
question, and see the scores, boxes or masks.

## Command line

```bash
vlmkit classify photo.jpg --labels "two cats" "one cat" "a dog"

vlmkit detect street.jpg --queries "a car" "a person" "a traffic light" \
    --threshold 0.2 --output boxes.jpg

vlmkit segment street.jpg --prompts "the road" "the sky" --output masks.jpg

vlmkit caption photo.jpg

vlmkit vqa kitchen.jpg --question "How many cups are on the table?"
```

Real output on the sample photo:

```text
$ vlmkit classify cats.jpg --labels "two cats" "three cats" "one cat"
77.39%  two cats
20.90%  three cats
 1.71%  one cat

$ vlmkit detect cats.jpg --queries "a cat" "a remote control" --threshold 0.3
 0.79  a remote control     (40, 73, 175, 117)
 0.71  a remote control     (334, 77, 368, 187)
 0.68  a cat                (6, 52, 325, 476)
 0.64  a cat                (341, 22, 640, 370)

$ vlmkit caption cats.jpg
two cats sleeping on a couch
```

Inputs may be local paths or `http(s)` URLs. Add `--json` for machine-readable output
and `--device cpu|cuda|mps` to pick the hardware (default: auto-detect).

## Python API

```python
from vlmkit import VisionToolkit
from vlmkit.visualize import draw_detections, draw_masks

kit = VisionToolkit(device="auto")

labels = kit.classify("photo.jpg", ["a cat", "a dog", "a bird"])
print(labels[0])                                  # e.g. Label(label='a cat', score=0.97)

detections = kit.detect("street.jpg", ["a car", "a person"], threshold=0.2)
for det in detections:
    print(det.label, round(det.score, 2), det.box.as_tuple())

masks = kit.segment("street.jpg", ["the road", "the sky"])
print([(m.label, f"{m.coverage:.0%}") for m in masks])

print(kit.caption("photo.jpg"))
print(kit.ask("kitchen.jpg", "What color is the fridge?"))
```

## REST API

```bash
vlmkit serve --host 0.0.0.0 --port 8000
```

```bash
curl -F "image=@photo.jpg" -F "labels=cat,dog,bird"            http://localhost:8000/classify
curl -F "image=@street.jpg" -F "queries=a car,a person"        http://localhost:8000/detect
curl -F "image=@street.jpg" -F "prompts=the road,the sky"      http://localhost:8000/segment
curl -F "image=@photo.jpg"                                     http://localhost:8000/caption
curl -F "image=@photo.jpg" -F "question=What is in the picture?" http://localhost:8000/vqa
```

`/segment` also returns each mask as a base64 PNG when you send `include_masks=true`.
Interactive docs are served at `http://localhost:8000/docs`.

## How it works

```mermaid
sequenceDiagram
    participant U as You
    participant T as VisionToolkit
    participant L as PipelineLoader
    participant M as Pretrained VLM
    U->>T: kit.detect("street.jpg", ["a car"])
    T->>T: load_image → RGB
    T->>L: get(task, model)
    alt first call for this task
        L->>M: download + load weights
    end
    L-->>T: cached model
    T->>M: image + text queries
    M-->>T: raw scores and boxes
    T-->>U: [Detection(label, score, box)] after threshold + NMS
```

## Project layout

```
src/vlmkit/
  config.py        default model ids and device resolution
  image_io.py      load images from paths, URLs, bytes or PIL
  types.py         Label / BBox / Detection / Mask result types
  loader.py        lazy, cached, thread-safe model loader
  backends/        CLIPSeg, captioning and VQA runners (work on transformers 4 and 5)
  tasks/           classify, detect, segment, caption, vqa
  visualize.py     draw boxes and mask overlays
  toolkit.py       high-level VisionToolkit facade
  cli.py           `vlmkit` command
  server.py        FastAPI app
  demo.py          Gradio web demo
scripts/           make_readme_images.py
tests/             unit tests (models are faked, no downloads)
```

## Development

```bash
pip install -e ".[dev]"
pytest
```

The test suite injects fake models, so it runs in seconds without a GPU
or any model download. To regenerate the README images with the real models:

```bash
pip install -e ".[models]"
python scripts/make_readme_images.py
```

## License

MIT

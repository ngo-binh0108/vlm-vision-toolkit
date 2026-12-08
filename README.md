# VLM Vision Toolkit

Zero-shot computer vision built on **pretrained vision-language models (VLMs)**.
There is no training and no fine-tuning: you describe what you want in plain text,
and the model does the rest at inference time.

| Task | Default model | What it does |
| --- | --- | --- |
| Zero-shot classification | `openai/clip-vit-base-patch32` | Ranks an image against any list of text labels |
| Open-vocabulary detection | `google/owlv2-base-patch16-ensemble` | Finds boxes for free-text queries ("a red car", "a dog") |
| Image captioning | `Salesforce/blip-image-captioning-base` | Writes a natural-language description of an image |
| Visual question answering | `dandelin/vilt-b32-finetuned-vqa` | Answers questions about an image |

All models load lazily from the Hugging Face Hub and are cached after first use.
Any compatible checkpoint can be swapped in with `--model`.

## Installation

```bash
git clone https://github.com/ngo-binh0108/vlm-vision-toolkit.git
cd vlm-vision-toolkit
pip install -e ".[models]"          # core + torch/transformers
pip install -e ".[models,server]"   # also the REST API
```

## Command line

```bash
# Zero-shot classification
vlmkit classify photo.jpg --labels "cat" "dog" "bird"

# Open-vocabulary detection, saving an annotated image
vlmkit detect street.jpg --queries "a car" "a person" "a traffic light" \
    --threshold 0.2 --output annotated.jpg

# Captioning
vlmkit caption photo.jpg

# Visual question answering
vlmkit vqa kitchen.jpg --question "How many cups are on the table?"
```

Inputs may be local paths or `http(s)` URLs. Add `--json` for machine-readable output
and `--device cpu|cuda|mps` to pick the hardware (default: auto-detect).

## Python API

```python
from vlmkit import VisionToolkit

kit = VisionToolkit(device="auto")

labels = kit.classify("photo.jpg", ["a cat", "a dog", "a bird"])
print(labels[0])                     # Label(label='a cat', score=0.97)

detections = kit.detect("street.jpg", ["a car", "a person"], threshold=0.2)
for det in detections:
    print(det.label, round(det.score, 2), det.box.as_tuple())

print(kit.caption("photo.jpg"))
print(kit.ask("kitchen.jpg", "What color is the fridge?"))
```

## REST API

```bash
vlmkit serve --host 0.0.0.0 --port 8000
```

```bash
curl -F "image=@photo.jpg" -F "labels=cat,dog,bird" http://localhost:8000/classify
curl -F "image=@street.jpg" -F "queries=a car,a person" http://localhost:8000/detect
curl -F "image=@photo.jpg" http://localhost:8000/caption
curl -F "image=@photo.jpg" -F "question=What is in the picture?" http://localhost:8000/vqa
```

Interactive docs are served at `http://localhost:8000/docs`.

## Project layout

```
src/vlmkit/
  config.py        device resolution and default model ids
  image_io.py      load images from paths, URLs, bytes or PIL
  types.py         Label / BBox / Detection result types
  loader.py        lazy, cached Hugging Face pipeline loader
  tasks/           classify, detect, caption, vqa
  visualize.py     draw detection boxes
  toolkit.py       high-level VisionToolkit facade
  cli.py           `vlmkit` command
  server.py        FastAPI app
tests/             unit tests (models are mocked, no downloads)
```

## Development

```bash
pip install -e ".[dev]"
pytest
```

The test suite injects fake pipelines, so it runs in seconds without a GPU
or any model download.

## License

MIT

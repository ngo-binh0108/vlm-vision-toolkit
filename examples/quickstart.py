"""End-to-end demo of every task on a public sample image.

Run:  pip install -e ".[models]" && python examples/quickstart.py
The first run downloads each model from the Hugging Face Hub (~2 GB total).
"""

from vlmkit.image_io import load_image
from vlmkit.toolkit import VisionToolkit
from vlmkit.visualize import draw_detections

# Two cats on a couch with remote controls (COCO val2017 #39769).
IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"


def main() -> None:
    kit = VisionToolkit(device="auto")
    image = load_image(IMAGE_URL)
    print(f"device: {kit.device}, image: {image.size}\n")

    print("== Zero-shot classification ==")
    for label in kit.classify(image, ["cats", "dogs", "a car", "a living room"]):
        print(f"  {label.score:6.2%}  {label.label}")

    print("\n== Open-vocabulary detection ==")
    detections = kit.detect(image, ["a cat", "a remote control"], threshold=0.2)
    for det in detections:
        print(f"  {det.score:.2f}  {det.label:<18} {tuple(round(v) for v in det.box.as_tuple())}")
    draw_detections(image, detections).save("detections.jpg")
    print("  saved detections.jpg")

    print("\n== Captioning ==")
    print(" ", kit.caption(image))

    print("\n== Visual question answering ==")
    for question in ["How many cats are there?", "What are the cats lying on?"]:
        print(f"  Q: {question}\n  A: {kit.ask(image, question)}")


if __name__ == "__main__":
    main()

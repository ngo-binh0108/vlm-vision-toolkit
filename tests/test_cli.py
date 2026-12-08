import json
import os

from vlmkit.cli import build_parser, run
from vlmkit.types import BBox, Detection, Label


class StubKit:
    def classify(self, image, labels, **kw):
        return [Label("dog", 0.8), Label("cat", 0.2)]

    def detect(self, image, queries, **kw):
        return [Detection("a car", 0.9, BBox(2, 2, 20, 20))]

    def caption(self, image, **kw):
        return "a red square"

    def answers(self, image, question, **kw):
        return [Label("red", 0.95)]


def run_cli(argv):
    return run(build_parser().parse_args(argv), kit=StubKit())


def test_classify_text_output(image_file, capsys):
    assert run_cli(["classify", image_file, "--labels", "dog", "cat"]) == 0
    out = capsys.readouterr().out
    assert "80.00%  dog" in out


def test_detect_json_and_annotated_output(image_file, tmp_path, capsys):
    target = tmp_path / "annotated.png"
    run_cli(["detect", image_file, "--queries", "a car", "--json", "--output", str(target)])
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["label"] == "a car"
    assert payload[0]["box"]["xmax"] == 20
    assert os.path.isfile(target)


def test_caption_and_vqa(image_file, capsys):
    run_cli(["caption", image_file])
    run_cli(["vqa", image_file, "-q", "what color?", "--json"])
    out = capsys.readouterr().out
    assert "a red square" in out
    assert '"label": "red"' in out

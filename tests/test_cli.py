import json
import os

from vlmkit.cli import build_parser, main, run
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


def test_unreadable_image_is_an_error_not_a_traceback(tmp_path, monkeypatch, capsys):
    from vlmkit import toolkit
    from vlmkit.image_io import load_image

    class LoadingKit:
        def __init__(self, device):
            pass

        def caption(self, image, **kw):
            load_image(image)

    monkeypatch.setattr(toolkit, "VisionToolkit", LoadingKit)
    path = tmp_path / "notes.png"
    path.write_text("not an image")
    assert main(["caption", str(path), "--device", "cpu"]) == 2
    assert "error: Not a readable image" in capsys.readouterr().err

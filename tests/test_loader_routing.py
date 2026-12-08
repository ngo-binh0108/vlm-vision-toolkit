"""default_factory must send each task to the right backend (no real models loaded)."""

import sys
import types

import pytest

from vlmkit import config, loader
from vlmkit.backends import captioner, clipseg, vqa


class Recorder:
    def __init__(self, model_id, device):
        self.args = (model_id, device)


@pytest.mark.parametrize(
    "task, module, cls_name",
    [
        (config.TASK_SEGMENT, clipseg, "CLIPSegRunner"),
        (config.TASK_CAPTION, captioner, "CaptionRunner"),
        (config.TASK_VQA, vqa, "VQARunner"),
    ],
)
def test_backend_tasks_use_backends(monkeypatch, task, module, cls_name):
    monkeypatch.setattr(module, cls_name, Recorder)
    runner = loader.default_factory(task, "some/model", "cpu")
    assert isinstance(runner, Recorder)
    assert runner.args == ("some/model", "cpu")


def test_pipeline_tasks_use_transformers_pipeline(monkeypatch):
    calls = []
    fake = types.ModuleType("transformers")
    fake.pipeline = lambda *a, **k: calls.append((a, k)) or "pipe"
    monkeypatch.setitem(sys.modules, "transformers", fake)
    assert loader.default_factory(config.TASK_DETECT, "m", "cpu") == "pipe"
    assert calls == [((config.TASK_DETECT,), {"model": "m", "device": "cpu"})]

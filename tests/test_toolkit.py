from vlmkit import config
from vlmkit.toolkit import VisionToolkit


def make_kit(fake_factory_cls):
    handlers = {
        config.TASK_CLASSIFY: lambda image, candidate_labels, hypothesis_template: [
            {"label": l, "score": 1.0 / len(candidate_labels)} for l in candidate_labels
        ],
        config.TASK_DETECT: lambda image, candidate_labels, threshold: [
            {"label": "a car", "score": 0.9, "box": {"xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4}}
        ],
        config.TASK_CAPTION: lambda image, **kw: [{"generated_text": "a red square"}],
        config.TASK_VQA: lambda image, question, top_k: [{"answer": "red", "score": 0.9}],
    }
    factory = fake_factory_cls(handlers)
    return VisionToolkit(device="cpu", factory=factory), factory


def test_toolkit_runs_every_task(fake_factory_cls, rgb_image):
    kit, _ = make_kit(fake_factory_cls)
    assert len(kit.classify(rgb_image, ["a", "b"])) == 2
    assert kit.detect(rgb_image, ["a car"])[0].box.as_tuple() == (1, 2, 3, 4)
    assert kit.caption(rgb_image) == "a red square"
    assert kit.ask(rgb_image, "what color?") == "red"


def test_toolkit_loads_each_model_once(fake_factory_cls, rgb_image):
    kit, factory = make_kit(fake_factory_cls)
    kit.caption(rgb_image)
    kit.caption(rgb_image)
    assert factory.created == [
        (config.TASK_CAPTION, config.DEFAULT_MODELS[config.TASK_CAPTION], "cpu")
    ]


def test_toolkit_model_override(fake_factory_cls, rgb_image):
    kit, factory = make_kit(fake_factory_cls)
    kit.caption(rgb_image, model="my/blip")
    assert factory.created[-1][1] == "my/blip"

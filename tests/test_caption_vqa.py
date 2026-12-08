import pytest

from vlmkit.tasks.caption import caption
from vlmkit.tasks.vqa import answer


def test_caption_unconditional(rgb_image):
    seen = {}

    def fake_blip(image, **kwargs):
        seen.update(kwargs)
        return [{"generated_text": "  a red square  "}]

    assert caption(fake_blip, rgb_image) == "a red square"
    assert "prompt" not in seen
    assert seen["generate_kwargs"] == {"max_new_tokens": 40}


def test_caption_with_prompt(rgb_image):
    def fake_blip(image, prompt, generate_kwargs):
        return [{"generated_text": f"{prompt} a red square"}]

    assert caption(fake_blip, rgb_image, prompt="a photo of") == "a photo of a red square"


def test_caption_rejects_bad_tokens(rgb_image):
    with pytest.raises(ValueError):
        caption(lambda *a, **k: [], rgb_image, max_new_tokens=0)


def test_vqa_sorts_and_limits(rgb_image):
    def fake_vilt(image, question, top_k):
        assert question == "what color?"
        return [{"answer": "blue", "score": 0.1}, {"answer": "red", "score": 0.85}]

    result = answer(fake_vilt, rgb_image, " what color? ", top_k=1)
    assert [(a.label, a.score) for a in result] == [("red", 0.85)]


def test_vqa_accepts_single_dict(rgb_image):
    result = answer(lambda **k: {"answer": "yes", "score": 0.9}, rgb_image, "is it red?")
    assert result[0].label == "yes"


def test_vqa_requires_question(rgb_image):
    with pytest.raises(ValueError):
        answer(lambda **k: [], rgb_image, "   ")

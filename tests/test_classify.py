import pytest

from vlmkit.tasks.classify import classify


def fake_clip(image, candidate_labels, hypothesis_template):
    assert hypothesis_template == "a photo of {}."
    scores = {"cat": 0.1, "dog": 0.7, "bird": 0.2}
    # Deliberately unsorted to check the task sorts results.
    return [{"label": label, "score": scores[label]} for label in candidate_labels]


def test_classify_sorts_by_score(rgb_image):
    result = classify(fake_clip, rgb_image, ["cat", "dog", "bird"])
    assert [r.label for r in result] == ["dog", "bird", "cat"]
    assert sum(r.score for r in result) == pytest.approx(1.0)


def test_classify_top_k_and_dedup(rgb_image):
    result = classify(fake_clip, rgb_image, [" cat ", "dog", "dog", "bird"], top_k=1)
    assert len(result) == 1
    assert result[0].label == "dog"


def test_classify_requires_two_labels(rgb_image):
    with pytest.raises(ValueError):
        classify(fake_clip, rgb_image, ["cat", "  "])


@pytest.mark.parametrize(
    "template",
    [
        "a photo",          # no slot at all
        "a {} photo of {}",  # two slots
        "a {0} photo",      # numbered field
        "a {label} photo",  # named field
    ],
)
def test_classify_rejects_bad_template(rgb_image, template):
    with pytest.raises(ValueError, match="template must contain"):
        classify(fake_clip, rgb_image, ["cat", "dog"], template=template)

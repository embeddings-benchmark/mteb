import pytest
from datasets import Dataset, DatasetDict
from PIL import Image

import mteb
from mteb.tasks.image_text_pair_classification.eng.sugar_crepe import SugarCrepe


@pytest.mark.parametrize(
    ("negative", "text_acc"), [([1.0, 0.0], 0.0), ([0.0, 1.0], 1.0)]
)
def test_sugar_crepe_requires_a_strictly_better_caption(
    monkeypatch: pytest.MonkeyPatch, negative: list[float], text_acc: float
) -> None:
    torch = pytest.importorskip("torch")
    model = mteb.get_model("mteb/baseline-random-encoder")
    task = SugarCrepe()
    task.dataset = DatasetDict(
        {
            "test": Dataset.from_dict(
                {
                    "images": [Image.new("RGB", (4, 4))],
                    "caption": ["A dog chases a cat."],
                    "negative_caption": ["A cat chases a dog."],
                }
            )
        }
    )
    task.data_loaded = True

    def encode(inputs, **kwargs: object):
        batch = next(iter(inputs))
        if "text" in batch:
            return torch.tensor([[1.0, 0.0], negative])
        return torch.tensor([[1.0, 0.0]])

    monkeypatch.setattr(model, "encode", encode)
    (result,) = mteb.evaluate(model, task, cache=None, num_proc=1)

    scores = result.scores["test"][0]
    assert scores["text_acc"] == text_acc
    assert scores["image_acc"] == 0.0


def test_compositionality_requires_a_unique_top_image() -> None:
    torch = pytest.importorskip("torch")
    task = SugarCrepe()

    scores = task._compute_metrics([torch.ones((2, 1))], 2, 1)

    assert scores == {"text_acc": 0.0, "image_acc": 0.0, "accuracy": 0.0}

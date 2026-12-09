from collections.abc import Iterable

import datasets
import pytest
from datasets import Dataset, DatasetDict
from PIL import Image

import mteb


@pytest.mark.parametrize(
    ("task_name", "negative", "text_acc"),
    [
        ("SugarCrepe", [1.0, 0.0], 1.0),
        ("SugarCrepe.v2", [1.0, 0.0], 0.0),
        ("SugarCrepe", [0.0, 1.0], 1.0),
        ("SugarCrepe.v2", [0.0, 1.0], 1.0),
    ],
)
def test_sugar_crepe_scoring_by_task_version(
    monkeypatch: pytest.MonkeyPatch,
    task_name: str,
    negative: list[float],
    text_acc: float,
) -> None:
    torch = pytest.importorskip("torch")
    model = mteb.get_model("mteb/baseline-random-encoder")
    task = mteb.get_task(task_name)
    dataset = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "images": [Image.new("RGB", (4, 4))],
                    "caption": ["A dog chases a cat."],
                    "negative_caption": ["A cat chases a dog."],
                }
            )
        }
    )
    monkeypatch.setattr(datasets, "load_dataset", lambda **kwargs: dataset)

    def encode(inputs: Iterable[dict[str, object]], **kwargs: object):
        batch = next(iter(inputs))
        if "text" in batch:
            return torch.tensor([[1.0, 0.0], negative])
        return torch.tensor([[1.0, 0.0]])

    monkeypatch.setattr(model, "encode", encode)
    (result,) = mteb.evaluate(model, task, cache=None, num_proc=1)

    assert result.task_name == task_name
    assert task.prediction_file_name == f"{task_name}_predictions.json"
    assert result.scores["test"][0]["text_acc"] == text_acc

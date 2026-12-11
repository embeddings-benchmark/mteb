"""Label-prior baseline for the multilabel cinematic probes (CameraBenchRotationProbe, CameraBenchTranslationProbe, VADBTagProbe).

Question: do the models beat "always rank the tags by how often they occur"? The random-encoder baseline is a weaker floor,
because random features add noise on top of the label frequencies.

Two numbers per task:
  * constant-encoder LRAP: the task's own evaluator (same 8-per-tag train subsample, 10 experiments, same test split) with an
    encoder that returns the same vector for every clip, so the classifier can only learn the tag frequencies of its
    train subsample. Nothing is decoded and no GPU is needed, but the dataset must be downloaded (VADB reads its archive).
  * natural prior LRAP: tags ranked by their frequency in the whole train split, scored on the test labels.

usage (from the repository root, inside any cinematic venv; CPU is enough):
    PYTHONPATH=$PWD .venv-cinematic-video-tf5/bin/python scripts/label_prior_baseline.py --output_folder label-prior

Prints one table and writes <output_folder>/summary.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import label_ranking_average_precision_score
from sklearn.preprocessing import MultiLabelBinarizer

import mteb
from mteb.models.model_meta import ModelMeta

TASKS = ["CameraBenchRotationProbe", "CameraBenchTranslationProbe", "VADBTagProbe"]


class ConstantEncoder:
    """Returns the same embedding for every input and never touches the video."""

    mteb_model_meta: ModelMeta | None = None

    def __init__(self, model_name: str = "", revision: str | None = None, **kwargs: Any) -> None:
        pass

    def encode(self, inputs, *, task_metadata, hf_split, hf_subset, prompt_type=None, **kwargs):
        return np.ones((len(inputs.dataset), 8), dtype=np.float32)

    def similarity(self, embeddings1, embeddings2):
        return np.ones((len(embeddings1), len(embeddings2)), dtype=np.float32)

    def similarity_pairwise(self, embeddings1, embeddings2):
        return np.ones(len(embeddings1), dtype=np.float32)


ConstantEncoder.mteb_model_meta = ModelMeta(
    loader=ConstantEncoder,
    name="local/constant-encoder",
    revision="1",
    languages=None,
    open_weights=True,
    release_date=None,
    n_parameters=0,
    n_embedding_parameters=0,
    memory_usage_mb=0,
    license="mit",
    max_tokens=np.inf,
    reference=None,
    similarity_fn_name="cosine",
    framework=[],
    use_instructions=False,
    public_training_code=None,
    public_training_data=None,
    training_datasets=set(),
    modalities=["text", "image", "audio", "video"],
    model_type=["dense"],
    embed_dim=8,
)


def natural_prior_lrap(task) -> dict[str, float]:
    task.load_data()
    # a DatasetDict of splits (the usual case for these tasks), or one level deeper with a subset name
    splits = task.dataset if "train" in task.dataset else task.dataset[next(iter(task.dataset))]
    train, test = splits["train"], splits["test"]
    binarizer = MultiLabelBinarizer()
    y_train = binarizer.fit_transform(train[task.label_column_name])
    y_test = binarizer.transform(test[task.label_column_name])
    freq = y_train.mean(axis=0)
    scores = np.tile(freq, (len(y_test), 1))
    return {
        "natural_prior_lrap": float(label_ranking_average_precision_score(y_test, scores)),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_tags": int(y_train.shape[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_folder", default="label-prior")
    parser.add_argument("--tasks", nargs="*", default=TASKS)
    args = parser.parse_args()
    out = Path(args.output_folder)
    out.mkdir(parents=True, exist_ok=True)

    summary: dict[str, dict[str, float]] = {}
    for name in args.tasks:
        task = mteb.get_task(name)
        res = natural_prior_lrap(task)
        results = mteb.evaluate(
            ConstantEncoder.mteb_model_meta,
            task,
            cache=None,
            overwrite_strategy="always",
            show_progress_bar=False,
        )
        scores = results[0].scores["test"][0]
        res["constant_encoder_lrap"] = float(scores["lrap"])
        summary[name] = res
        print(name, json.dumps(res))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n%-30s %12s %12s" % ("task", "constant-enc", "natural"))
    for name, r in summary.items():
        print("%-30s %12.4f %12.4f" % (name, r["constant_encoder_lrap"], r["natural_prior_lrap"]))


if __name__ == "__main__":
    main()

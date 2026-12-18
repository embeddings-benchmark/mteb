from unittest.mock import patch

import datasets
import huggingface_hub
import pytest
from datasets import Dataset, DatasetDict

import mteb
from mteb.abstasks.retrieval_dataset_loaders import RetrievalDatasetLoader


@pytest.mark.parametrize(
    "task",
    [
        mteb.get_task("DiaBlaBitextMining", hf_subsets=["fr-en"]),
        mteb.get_task("AmazonCounterfactualClassification", hf_subsets=["en"]),
        mteb.get_task("WikiClusteringP2P", hf_subsets=["bs"]),
        mteb.get_task("MultiEURLEXMultilabelClassification", hf_subsets=["en"]),
        mteb.get_task("OpusparcusPC", hf_subsets=["en"]),
        mteb.get_task("STS17MultilingualVisualSTS", hf_subsets=["en-en"]),
    ],
)
def test_multilingual_load_data(task):
    dummy_dataset = DatasetDict({"test": Dataset.from_dict({"text": ["test"]})})

    with patch("mteb.abstasks.abstask.load_dataset") as mock_load:
        mock_load.return_value = dummy_dataset
        task.load_data()

    assert mock_load.called
    assert task.dataset is not None
    assert len(task.dataset) == 1


@pytest.mark.parametrize(
    "task",
    [
        mteb.get_task("MIRACLRetrievalHardNegatives", languages=["eng"]),
    ],
)
def test_multilingual_retrieval_load_data(task):
    dummy_split = {
        "corpus": Dataset.from_dict({"id": ["d1"], "text": ["doc"]}),
        "queries": Dataset.from_dict({"id": ["q1"], "text": ["query"]}),
        "relevant_docs": {"q1": {"d1": 1}},
        "top_ranked": None,
    }

    with patch("mteb.abstasks.retrieval.RetrievalDatasetLoader.load") as mock_load:
        mock_load.return_value = dummy_split
        task.load_data()

    assert mock_load.called
    assert task.dataset is not None
    assert len(task.dataset) == 1


def test_retrieval_loader_finds_cached_configs_offline(tmp_path, monkeypatch):
    # A dataset in the Hub cache with a top_ranked config, as `load_dataset` leaves it after an online run
    revision = "0" * 40
    repo_cache = tmp_path / "datasets--org--cached-dataset"
    snapshot = repo_cache / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (repo_cache / "refs").mkdir()
    (repo_cache / "refs" / "main").write_text(revision)
    (snapshot / "README.md").write_text(
        "---\nconfigs:\n"
        "- config_name: default\n  data_files: qrels.jsonl\n"
        "- config_name: top_ranked\n  data_files: top_ranked.jsonl\n---\n"
    )
    (snapshot / "qrels.jsonl").write_text(
        '{"query-id": "q1", "corpus-id": "d1", "score": 1}\n'
    )
    (snapshot / "top_ranked.jsonl").write_text(
        '{"query-id": "q1", "corpus-ids": ["d1"]}\n'
    )
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(datasets.config, "HF_DATASETS_OFFLINE", True)

    loader = RetrievalDatasetLoader("org/cached-dataset", revision=revision)
    assert "top_ranked" in loader.dataset_configs


def test_retrieval_loader_finds_prepared_configs_offline(tmp_path, monkeypatch):
    # No dataset card in the Hub cache (datasets<3), only the configs `load_dataset` prepared in an online run
    revision = "1" * 40
    for config in ["default", "corpus", "top_ranked"]:
        (
            tmp_path / "datasets" / "org___cached_dataset" / config / "0.0.0" / revision
        ).mkdir(parents=True)
    # An interrupted download leaves a folder that `datasets` cannot load
    (
        tmp_path
        / "datasets"
        / "org___cached_dataset"
        / "instruction"
        / "0.0.0"
        / f"{revision}.incomplete"
    ).mkdir(parents=True)
    monkeypatch.setattr(
        huggingface_hub.constants, "HF_HUB_CACHE", str(tmp_path / "hub")
    )
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(datasets.config, "HF_DATASETS_OFFLINE", True)
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "datasets")

    loader = RetrievalDatasetLoader("org/CachedDataset", revision=revision[:7])
    assert loader.dataset_configs == ["corpus", "default", "top_ranked"]

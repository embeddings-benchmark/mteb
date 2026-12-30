import pytest
from datasets import Dataset, DatasetDict

from mteb.abstasks.clustering import AbsTaskClustering
from mteb.mocks import LegacyMockClusteringFastTask


@pytest.mark.parametrize("dataset", AbsTaskClustering.__subclasses__())
def test_clustering_fast_datasets(dataset):
    assert (
        (
            dataset.max_document_to_embed is None
            and dataset.max_fraction_of_documents_to_embed is not None
            and dataset.max_fraction_of_documents_to_embed > 0
        )
        or (
            dataset.max_document_to_embed is not None
            and dataset.max_document_to_embed > 0
            and dataset.max_fraction_of_documents_to_embed is None
        )
        or (
            dataset.max_document_to_embed is None
            and dataset.max_fraction_of_documents_to_embed is None
        )
    )


@pytest.mark.parametrize(
    ("sentences", "labels", "labels_per_text"),
    [
        (["a", "b", "c"], [["cs", "ai"], ["cs", "lg"], ["math"]], (1, 5 / 3, 2)),
        ([["a", "b"], ["c"]], [["cs", "math"], ["cs"]], (1, 1, 1)),
    ],
    ids=["hierarchical labels", "grouped inputs"],
)
def test_statistics_count_labels_per_text(sentences, labels, labels_per_text):
    task = LegacyMockClusteringFastTask()
    task.dataset = DatasetDict(
        {"test": Dataset.from_dict({"sentences": sentences, "labels": labels})}
    )
    task.data_loaded = True

    stats = task._calculate_descriptive_statistics_from_split("test")

    assert stats["num_samples"] == 3
    label_stats = stats["labels_statistics"]
    assert (
        label_stats["min_labels_per_text"],
        label_stats["average_label_per_text"],
        label_stats["max_labels_per_text"],
    ) == pytest.approx(labels_per_text)
    assert label_stats["labels"]["cs"] == {"count": 2}

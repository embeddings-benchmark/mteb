import json
import re
from collections import Counter
from typing import Any

import pytest

import mteb
from mteb._requires_package import _unmet_requirement
from mteb.benchmarks._create_table import _zero_shot_pct_cached
from mteb.get_tasks import _TASKS_REGISTRY
from mteb.models.model_implementations import get_all_model_meta_objects
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import OutputDType

# Historic models with n_embedding_parameters=None. Do NOT add new models to this list.
_MISSING_N_EMBEDDING_MODELS = [
    "ApsaraStackMaaS/EvoQwen2.5-VL-Retriever-3B-v1",
    "ApsaraStackMaaS/EvoQwen2.5-VL-Retriever-7B-v1",
    "BAAI/bge-visualized-base",
    "BAAI/bge-visualized-m3",
    "ByteDance/ListConRanker",
    "Bytedance/Seed1.6-embedding",
    "GritLM/GritLM-8x7B",
    "NovaSearch/stella_en_400M_v5",
    "QuanSun/EVA02-CLIP-B-16",
    "QuanSun/EVA02-CLIP-L-14",
    "QuanSun/EVA02-CLIP-bigE-14",
    "QuanSun/EVA02-CLIP-bigE-14-plus",
    "Salesforce/SFR-Embedding-Code-2B_R",
    "Snowflake/snowflake-arctic-embed-m-long",
    "TencentBAC/Conan-embedding-v2",
    "TomoroAI/tomoro-colqwen3-embed-4b",
    "TomoroAI/tomoro-colqwen3-embed-8b",
    "ai-sage/Giga-Embeddings-instruct",
    "consciousAI/cai-stellaris-text-embeddings",
    "deepvk/USER2-base",
    "deepvk/USER2-small",
    "facebook/SONAR",
    "jinaai/jina-clip-v1",
    "jinaai/jina-reranker-v2-base-multilingual",
    "jxm/cde-small-v1",
    "jxm/cde-small-v2",
    "laion/CLIP-ViT-B-16-DataComp.XL-s13B-b90K",
    "laion/CLIP-ViT-B-32-DataComp.XL-s13B-b90K",
    "laion/CLIP-ViT-g-14-laion2B-s34B-b88K",
    "microsoft/LLM2CLIP-Openai-B-16",
    "microsoft/LLM2CLIP-Openai-L-14-224",
    "microsoft/LLM2CLIP-Openai-L-14-336",
    "nomic-ai/colnomic-embed-multimodal-3b",
    "nomic-ai/colnomic-embed-multimodal-7b",
    "nomic-ai/nomic-embed-text-v1",
    "nomic-ai/nomic-embed-text-v1-ablated",
    "nomic-ai/nomic-embed-text-v1-unsupervised",
    "nomic-ai/nomic-embed-text-v1.5",
    "nomic-ai/nomic-embed-vision-v1.5",
    "nyu-visionx/moco-v3-vit-b",
    "nyu-visionx/moco-v3-vit-l",
    "samaya-ai/promptriever-llama2-7b-v1",
    "samaya-ai/promptriever-llama3.1-8b-instruct-v1",
    "samaya-ai/promptriever-llama3.1-8b-v1",
    "vidore/colSmol-256M",
    "vidore/colSmol-500M",
    "vidore/colpali-v1.1",
    "vidore/colpali-v1.2",
    "vidore/colpali-v1.3",
    "vidore/colqwen2-v1.0",
    "vidore/colqwen2.5-v0.2",
    "mongodb/voyage-multimodal-3",
    "OrlikB/KartonBERT-USE-base-v1",
    "OrlikB/st-polish-kartonberta-base-alpha-v1",
    "jinaai/jina-clip-v2",
    "baseline/Human",
    "VAGOsolutions/SauerkrautLM-ColLFM2-450M-v0.1",
    "MCINext/Hakim",
    "MCINext/Hakim-small",
    "MCINext/Hakim-unsup",
    # audio models
    "laion/larger_clap_general",
    "laion/larger_clap_music",
    "laion/larger_clap_music_and_speech",
    "lyrebird/wav2clip",
    "microsoft/msclap-2022",
    "microsoft/msclap-2023",
    "Qwen/Qwen2-Audio-7B",
    "OpenMuQ/MuQ-MuLan-large",
    "microsoft/speecht5_asr",
    "microsoft/speecht5_tts",
    "microsoft/speecht5_multimodal",
]


def test_model_meta_hashable():
    """Test that ModelMeta is hashable and considers experiment_kwargs in hash/equality."""
    model1 = ModelMeta.create_empty(
        overwrites=dict(
            name="test/test_model",
            revision="test_rev",
            embed_dim=384,
            experiment_kwargs={"param1": "value1"},
        )
    )

    same_run = model1.model_copy(update={"contacts": ["other"]})
    assert model1 == same_run
    assert hash(model1) == hash(same_run)
    assert len({model1, same_run}) == 1

    for change in (
        {"name": "test/other"},
        {"revision": "other"},
        {"embed_dim": 512},
        {"experiment_kwargs": {"param1": "value2"}},
    ):
        assert model1 != model1.model_copy(update=change)


@pytest.mark.parametrize(
    "training_datasets",
    [
        {"Touche2020"},  # parent task
        {"Touche2020-NL"},  # child task
    ],
)
def test_model_similar_tasks(training_datasets):
    dummy_model_meta = ModelMeta(
        name="test/test_model",
        revision="test",
        release_date=None,
        languages=None,
        loader=None,
        n_parameters=None,
        memory_usage_mb=None,
        max_tokens=None,
        embed_dim=None,
        license=None,
        open_weights=None,
        public_training_code=None,
        public_training_data=None,
        framework=[],
        reference=None,
        similarity_fn_name=None,
        use_instructions=None,
        training_datasets=training_datasets,
        adapted_from=None,
        superseded_by=None,
    )
    expected = sorted(
        [
            "MultilingualNanoTouche2020Retrieval",
            "NanoTouche2020Retrieval",
            "Touche2020",
            "Touche2020-Fa",
            "Touche2020-Fa.v2",
            "Touche2020-NL",
            "Touche2020-VN",
            "Touche2020-PL",
            "Touche2020Decontaminated",
            "Touche2020Retrieval.v3",
        ]
    )
    assert sorted(dummy_model_meta.get_training_datasets()) == expected


def test_similar_tasks_superseded_by():
    """Banking77Classification in model training data, but Banking77Classification.v2 version not"""
    model_meta = mteb.get_model_meta("BAAI/bge-multilingual-gemma2")
    assert "Banking77Classification.v2" in model_meta.get_training_datasets()


def _openness_meta(**overwrites: Any) -> ModelMeta:
    return ModelMeta.create_empty(
        overwrites={"name": "test/openness", "revision": "test", **overwrites}
    )


@pytest.mark.parametrize("license_name", ["apache-2.0", "openmdw-1.1"])
def test_openness_score_all_dimensions(license_name: str):
    meta = _openness_meta(
        open_weights=True,
        license=license_name,
        public_training_code="https://github.com/example/train",
        public_training_data="https://huggingface.co/datasets/example",
        citation="@article{example}",
    )
    assert meta.open_license is True
    assert meta.openness_score == 6
    assert all(meta.openness.values())


def test_openness_score_none():
    meta = _openness_meta(
        open_weights=False,
        license=None,
        public_training_code=None,
        public_training_data=None,
        citation=None,
    )
    assert meta.open_license is False
    # "model card" is always True, so a fully closed model still scores 1
    assert meta.openness_score == 1
    assert meta.openness["model card"] is True
    assert not any(v for k, v in meta.openness.items() if k != "model card")


def test_openness_non_open_license_not_counted():
    meta = _openness_meta(open_weights=True, license="cc-by-nc-4.0")
    assert meta.open_license is False
    assert meta.openness["open weights"] is True
    assert meta.openness["open license"] is False
    assert meta.openness_score == 2


def test_model_name_without_prefix():
    with pytest.raises(ValueError, match="Model name must be in the format"):
        ModelMeta(
            name="test_model",
            revision="test",
            release_date=None,
            languages=None,
            loader=None,
            n_parameters=None,
            memory_usage_mb=None,
            max_tokens=None,
            embed_dim=None,
            license=None,
            open_weights=None,
            public_training_code=None,
            public_training_data=None,
            framework=[],
            reference=None,
            similarity_fn_name=None,
            use_instructions=None,
            training_datasets=None,
            adapted_from=None,
            superseded_by=None,
        )


def test_model_training_dataset_adapted():
    model_meta = mteb.get_model_meta("deepvk/USER-bge-m3")
    assert model_meta.adapted_from == "BAAI/bge-m3"
    # MIRACLRetrieval not in training_datasets of deepvk/USER-bge-m3, but in
    # training_datasets of BAAI/bge-m3
    assert "MIRACLRetrieval" in model_meta.get_training_datasets()


def test_zero_shot_percentage_does_not_lose_a_point():
    """9 of 20 tasks are zero-shot, which is 45%. Float division gives 44.999..."""
    model_meta = mteb.get_model_meta("intfloat/multilingual-e5-small")
    trained = sorted(model_meta.get_training_datasets())[:11]
    tasks = trained + [f"UnseenTask{i}" for i in range(9)]

    assert model_meta.zero_shot_percentage(tasks) == 45
    assert _zero_shot_pct_cached(model_meta.name, tuple(tasks)) == 45


@pytest.mark.parametrize(
    ("model_name", "expected_memory"),
    [
        ("intfloat/e5-mistral-7b-instruct", 13563),  # multiple safetensors
        ("NovaSearch/jasper_en_vision_language_v1", 3802),  # bf16
        ("intfloat/multilingual-e5-small", 449),  # safetensors
        ("BAAI/bge-m3", 2167),  # pytorch_model.bin
    ],
)
def test_model_memory_usage(model_name: str, expected_memory: int | None):
    meta = mteb.get_model_meta(model_name)
    assert meta.memory_usage_mb is not None
    used_memory = round(meta.memory_usage_mb)
    assert used_memory == expected_memory


def test_model_memory_usage_api_model():
    meta = mteb.get_model_meta("openai/text-embedding-3-large")
    assert meta.memory_usage_mb is None


def test_model_names_are_registered_once():
    """The registry keeps one entry per name, and the order of the files decides which."""
    metas = {id(meta): meta for meta in get_all_model_meta_objects()}
    counts = Counter(meta.name for meta in metas.values())
    assert [name for name, count in counts.items() if count > 1] == []


@pytest.mark.parametrize("model_meta", mteb.get_model_metas())
def test_check_model_name_and_revision(model_meta: ModelMeta):
    assert model_meta.name is not None
    assert model_meta.revision is not None
    assert model_meta.name != model_meta.superseded_by


# Models added before this check that set `public_training_data=True`. `True` is still
# accepted by ModelMeta for backward compatibility, but new models must provide a link.
_PUBLIC_TRAINING_DATA_TRUE_ALLOWLIST = {
    "Alibaba-NLP/UEmbed-2B",
    "Alibaba-NLP/UEmbed-4B",
    "Alibaba-NLP/UEmbed-9B",
    "Shuu12121/NightOwl-CodeEmbedding",
    "kakaobrain/align-base",
    "naver/splade-v3",
    "naver/splade_v2_distil",
    "naver/v-splade-efficient",
    "naver/v-splade-quality",
    "opensearch-project/opensearch-neural-sparse-encoding-doc-v1",
    "opensearch-project/opensearch-neural-sparse-encoding-doc-v2-distill",
    "opensearch-project/opensearch-neural-sparse-encoding-doc-v2-mini",
    "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill",
    "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte",
    "opensearch-project/opensearch-neural-sparse-encoding-v2-distill",
}


@pytest.mark.parametrize("model_meta", mteb.get_model_metas())
def test_public_training_code_and_data_are_not_true(model_meta: ModelMeta):
    """Public training code/data should be a link (or None/False), not just `True`."""
    if model_meta.name in _PUBLIC_TRAINING_DATA_TRUE_ALLOWLIST:
        pytest.skip(reason="public_training_data=True kept for backward compatibility")
    assert model_meta.public_training_code is not True, (
        f"{model_meta.name}: public_training_code should be a link to the code, not True"
    )
    assert model_meta.public_training_data is not True, (
        f"{model_meta.name}: public_training_data should be a link to the data, not True"
    )


@pytest.mark.parametrize("model_meta", mteb.get_model_metas())
def test_check_training_datasets_can_be_derived(model_meta: ModelMeta):
    # E.g. if a model if adapted_from is set to the model itself, this would cause infinite recursion. This ensures that this attribute can be called
    # without issues.
    # https://github.com/embeddings-benchmark/mteb/pull/3565
    assert model_meta.name != model_meta.adapted_from, (
        f"Model name and adapter model should be different. Got {model_meta.name} and {model_meta.adapted_from}"
    )
    # Training datasets are inherited by model name, so they are silently lost for a URL or a local path.
    assert not (model_meta.adapted_from or "").startswith(("http", "/")), (
        f"adapted_from should be a model name. Got {model_meta.adapted_from}"
    )
    model_meta.get_training_datasets()


_TASK_NAMES_LOWER = {name.lower(): name for name in _TASKS_REGISTRY}


@pytest.mark.parametrize("model_meta", mteb.get_model_metas())
def test_training_datasets_match_task_name_casing(model_meta: ModelMeta):
    # Zero-shot checks compare names exactly, so "HotPotQA" would not match the "HotpotQA" task.
    for dataset in model_meta.training_datasets or []:
        task_name = _TASK_NAMES_LOWER.get(dataset.lower())
        assert task_name is None or task_name == dataset, (
            f"{model_meta.name}: training dataset {dataset!r} should be spelled {task_name!r}"
        )


def test_cross_encoders_declare_no_output_dtypes():
    """Cross-encoders return scores, not embeddings, so they have no output_dtypes."""
    declared = {
        meta.name: meta.output_dtypes
        for meta in mteb.get_model_metas(model_types=["cross-encoder"])
        if meta.output_dtypes is not None
    }
    assert not declared


@pytest.mark.parametrize("model_type", ["dense", "cross-encoder", "late-interaction"])
def test_get_model_metas_each_model_type(model_type):
    """Test filtering by each individual model type."""
    models = mteb.get_model_metas(model_types=[model_type])

    for model in models:
        assert model_type in model.model_type


def test_ensure_experiments_kwargs_passed():
    """
    Regression test to ensure that experiment kwargs are passed
    https://github.com/embeddings-benchmark/mteb/issues/4307
    """
    experiment = {"array_framework": "pytorch"}
    # should be passed when in all the following cases:
    model1 = mteb.get_model("mteb/baseline-random-encoder", **experiment)  # type: ignore[call-arg]

    meta = mteb.get_model_meta(
        "mteb/baseline-random-encoder",
        experiment_kwargs=experiment,
    )
    model2 = meta.load_model()

    meta = mteb.get_model_meta(
        "mteb/baseline-random-encoder",
    )
    model3 = meta.load_model(**experiment)  # type: ignore[call-arg]
    assert model1.array_framework == "pytorch"  # type: ignore[attr-defined]
    assert model2.array_framework == "pytorch"  # type: ignore[attr-defined]
    assert model3.array_framework == "pytorch"  # type: ignore[attr-defined]

    assert model1.mteb_model_meta.experiment_kwargs == experiment
    assert model2.mteb_model_meta.experiment_kwargs == experiment
    assert model3.mteb_model_meta.experiment_kwargs == experiment


def test_loader_kwargs_persisted_in_metadata():
    model = mteb.get_model(
        "mteb/baseline-random-encoder",
        not_existing_param=123,
    )

    assert hasattr(model, "mteb_model_meta")
    meta = model.mteb_model_meta

    assert "not_existing_param" in meta.loader_kwargs
    assert meta.loader_kwargs["not_existing_param"] == 123


def test_get_model_kwargs_does_not_mutate_registry_meta():
    model_name = "mteb/baseline-random-encoder"

    model = mteb.get_model(model_name, not_existing_param=123)
    assert model.mteb_model_meta.experiment_kwargs == {"not_existing_param": 123}

    current_registry_meta = mteb.get_model_meta(model_name)
    assert current_registry_meta.experiment_kwargs is None


def test_get_model_with_only_empty_kwargs_is_not_an_experiment():
    """`get_model(name, model_kwargs={})` shouldn't spin up a distinct experiment.

    An explicit-but-empty override changes nothing about the run, so it
    shouldn't generate a separate results folder from the base model.
    """
    model_name = "mteb/baseline-random-encoder"

    model = mteb.get_model(model_name, model_kwargs={})
    assert model.mteb_model_meta.experiment_kwargs is None
    # The loader still receives it — only experiment identity is affected.
    assert model.mteb_model_meta.loader_kwargs.get("model_kwargs") == {}


def test_get_model_meaningless_kwarg_dropped_alongside_meaningful_one():
    """A meaningless kwarg is dropped from the experiment identity; a real one stays."""
    model_name = "mteb/baseline-random-encoder"

    model = mteb.get_model(model_name, model_kwargs={}, not_existing_param=123)
    assert model.mteb_model_meta.experiment_kwargs == {"not_existing_param": 123}


def test_fill_missing_parameter():
    """Test that fill_missing parameter fetches missing metadata from HuggingFace Hub"""
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    meta_with_compute = mteb.get_model_meta(model_name, fill_missing=True)

    assert meta_with_compute.n_parameters is not None
    assert meta_with_compute.memory_usage_mb is not None


def test_raise_on_invalid_model_name():
    """Test that an error is raised for invalid model names."""
    with pytest.raises(KeyError):
        mteb.get_model_metas(
            ["mteb/baseline-bm25"]
        )  # invalid (but plausible user input)
    mdls = mteb.get_model_metas(["mteb/baseline-bm25s"])  # valid
    assert len(mdls) == 1


@pytest.mark.parametrize("model_names", [["bm25s"], ["bm25s", "mteb/baseline-bm25s"]])
def test_get_model_metas_renamed_model(model_names: list[str]):
    with pytest.warns(DeprecationWarning, match="has been renamed"):
        mdls = mteb.get_model_metas(model_names)
    assert [m.name for m in mdls] == ["mteb/baseline-bm25s"]


def test_get_model_metas_keeps_order_of_names():
    names = [m.name for m in mteb.get_model_metas()[:20]][::-1]
    assert [m.name for m in mteb.get_model_metas(names)] == names


@pytest.mark.parametrize(
    "model_meta",
    [m for m in mteb.get_model_metas(open_weights=True) if "text" in m.modalities],
)
def test_n_embedding_parameters(model_meta: ModelMeta):
    """
    Test that tracks models with n_embedding_parameters=None.
    Historic models (in _HISTORIC_MODELS) are allowed to have None values.
    New models must have n_embedding_parameters defined, otherwise the test fails.
    """
    if model_meta.name in _MISSING_N_EMBEDDING_MODELS:
        assert model_meta.n_embedding_parameters is None
    else:
        assert model_meta.n_embedding_parameters is not None, (
            f"New model '{model_meta.name}' must have n_embedding_parameters defined. "
            f"If this is a historic model, add it to _HISTORIC_MODELS in test_model_meta.py"
        )


def test_model_to_python():
    meta = mteb.get_model_meta("sentence-transformers/all-MiniLM-L6-v2")
    assert meta.to_python() == (
        """ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={},
    name='sentence-transformers/all-MiniLM-L6-v2',
    revision='8b3219a92973c328a8e22fadcfa821b5dc75636a',
    release_date='2021-08-30',
    languages=['eng-Latn'],
    n_parameters=22713216,
    n_active_parameters_override=None,
    n_embedding_parameters=11720448,
    memory_usage_mb=87.0,
    max_tokens=256.0,
    embed_dim=384,
    license='apache-2.0',
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=['Sentence Transformers', 'PyTorch', 'ONNX', 'safetensors', 'Transformers'],
    reference='https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2',
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets={'MSMARCO', 'MSMARCO-PL', 'MSMARCOHardNegatives', 'NQ', 'NQ-NL', 'NQ-PL', 'NQHardNegatives', 'NanoMSMARCORetrieval', 'NanoNQRetrieval', 'mMARCO-NL'},
    adapted_from=None,
    superseded_by=None,
    modalities=['text'],
    model_type=['dense'],
    citation='@misc{reimers_sentence-bert_2019,\\n  archiveprefix = {arXiv},\\n  author = {Nils Reimers and Iryna Gurevych},\\n  eprint = {1908.10084},\\n  primaryclass = {cs.CL},\\n  title = {Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks},\\n  url = {https://arxiv.org/abs/1908.10084},\\n  year = {2019},\\n}\\n',
    contacts=None,
    output_dtypes=OutputDType.FLOAT32,
    extra_requirements_groups=None,
)"""
    )


def test_model_meta_local_path():
    meta = ModelMeta.from_hub("/path/to/local/model")
    assert meta.name == "/path/to/local/model"
    assert meta.revision == "no_revision_available"


def test_load_cross_encoder_via_get_model_meta():
    """Test loading cross-encoder via get_model_meta() with automatic detection."""
    model_meta = mteb.get_model_meta("cross-encoder/ms-marco-TinyBERT-L2-v2")

    assert model_meta.model_type == ["cross-encoder"]
    assert model_meta.is_cross_encoder
    assert model_meta.loader.__name__ == "CrossEncoderWrapper"


def test_load_sentence_transformer_via_get_model_meta():
    """Test loading sentence transformer via get_model_meta()."""
    model_meta = mteb.get_model_meta("sentence-transformers/all-MiniLM-L6-v2")

    assert model_meta.model_type == ["dense"]
    assert not model_meta.is_cross_encoder
    assert model_meta.loader.__name__ == "SentenceTransformerEncoderWrapper"


def test_with_precision_preserves_experiment_kwargs():
    meta = ModelMeta.create_empty({"experiment_kwargs": {"embed_dim": 10}})
    quantized = meta._with_encode_kwargs({"precision": "int8"})
    assert quantized.experiment_name == "embed_dim_10__output_dtypes_int8"
    assert quantized._with_encode_kwargs({"precision": "int8"}) is quantized
    assert meta.experiment_name == "embed_dim_10"


@pytest.mark.parametrize(
    ("embed_dim", "truncate_dim", "expected_dim"),
    [
        (1024, 64, 64),
        (1024, 128, 128),
        (1024, 1024, 1024),
        (1024, 2048, 1024),
        ([128, 1024, 64], 256, 256),
        ([128, 1024, 64], 2048, 1024),
        (None, 64, None),
    ],
)
def test_with_truncate_dim_records_effective_dimension(
    embed_dim, truncate_dim, expected_dim
):
    meta = ModelMeta.create_empty({"embed_dim": embed_dim})
    kwargs = {"truncate_dim": truncate_dim}
    run_meta = meta._with_encode_kwargs(kwargs)

    assert run_meta.embed_dim == expected_dim
    assert run_meta.experiment_kwargs == kwargs
    assert run_meta.experiment_name == f"truncate_dim_{truncate_dim}"
    assert run_meta._with_encode_kwargs(kwargs) is run_meta
    assert meta.embed_dim == embed_dim
    assert meta.experiment_kwargs is None
    assert meta._with_encode_kwargs({"truncate_dim": None, "batch_size": 8}) is meta


def test_load_model_with_experiments():
    model_name = "mteb/baseline-random-encoder"

    model1 = mteb.get_model(model_name, param=1)
    model_meta = mteb.get_model_meta(model_name, experiment_kwargs={"param": 1})

    assert model_meta.experiment_name == model1.mteb_model_meta.experiment_name

    # test that experiment params are correctly passed from meta to model
    model2 = mteb.get_model(model_name, param=2, other_param="value")
    model_meta2 = mteb.get_model_meta(model_name, experiment_kwargs={"param": 2})
    model_from_meta2 = model_meta2.load_model(other_param="value")
    assert (
        model2.mteb_model_meta.experiment_name
        == model_from_meta2.mteb_model_meta.experiment_name
    )


def test_get_model_metas_modalities_subset():
    models = mteb.get_model_metas(modalities=["text"])

    assert len(models) > 0
    for model in models:
        assert "text" in model.modalities


def test_get_model_metas_modalities_exact():
    models = mteb.get_model_metas(modalities=["text"], exclusive_modality_filter=True)

    assert len(models) > 0
    for model in models:
        assert set(model.modalities) == {"text"}


def test_get_model_metas_without_modality_filter_returns_more_models():
    all_models = mteb.get_model_metas()
    text_models = mteb.get_model_metas(modalities=["text"])

    assert len(all_models) > len(text_models)


def test_model_meta_dependencies_success():
    model_meta = mteb.get_model_meta("mteb/baseline-random-encoder").model_copy(
        update={
            "required_dependencies": ["transformers", "sentence-transformers>1.0.0"],
        }
    )
    model_meta._check_requirements()


def test_model_meta_dependencies_not_existing_group():
    model_meta = mteb.get_model_meta("mteb/baseline-random-encoder").model_copy(
        update={
            "extra_requirements_groups": ["test_group"],
        }
    )
    with pytest.raises(
        ValueError,
        match=r"Unknown extras group\(s\) for mteb: \['test_group'\]. .*",
    ):
        model_meta._check_requirements()


@pytest.mark.parametrize(
    ("entries", "command"),
    [
        (["transformers>=999.0.0"], 'pip install mteb "transformers>=999.0.0"'),
        (
            ["image", "transformers>=999.0.0"],
            'pip install mteb[image] "transformers>=999.0.0"',
        ),
    ],
)
def test_model_meta_version_not_met(entries: list[str], command: str):
    """An entry with a version is checked as a requirement and is part of the install command."""
    model_meta = mteb.get_model_meta("mteb/baseline-random-encoder").model_copy(
        update={"extra_requirements_groups": entries}
    )
    with pytest.raises(
        ImportError,
        match=r"(?s)transformers>=999\.0\.0 \(installed: .*"
        + re.escape(f"You can install it with `{command}`."),
    ):
        model_meta._check_requirements()


def test_model_meta_auto_install_version(monkeypatch: pytest.MonkeyPatch):
    """mteb is installed together with the version, so that its dependencies are resolved again."""
    model_meta = mteb.get_model_meta("mteb/baseline-random-encoder").model_copy(
        update={"extra_requirements_groups": ["transformers>=999.0.0"]}
    )
    monkeypatch.setenv("MTEB_AUTO_INSTALL_EXTRAS", "1")
    monkeypatch.setattr("mteb._requires_package.shutil.which", lambda _: None)
    commands: list[list[str]] = []
    monkeypatch.setattr(
        "mteb._requires_package.subprocess.run",
        lambda command, check: commands.append(command),
    )

    with pytest.raises(ImportError):
        model_meta._check_requirements()

    assert [command[-2:] for command in commands] == [["mteb", "transformers>=999.0.0"]]


def test_unmet_requirement_accepts_prerelease(monkeypatch: pytest.MonkeyPatch):
    """A version installed from git, like 5.21.0.dev0, meets a lower bound below it."""
    monkeypatch.setattr("importlib.metadata.version", lambda _: "5.21.0.dev0")
    assert _unmet_requirement("transformers>=5.15.0") is None


def test_model_meta_dependencies_not_installed_group():
    model_meta = mteb.get_model_meta("google/vggish").model_copy(
        update={
            "extra_requirements_groups": ["codecarbon"],
        }
    )
    with pytest.raises(
        ImportError,
        match=(
            'Model google/vggish is missing required dependencies:( torchaudio; extra == "audio",)? '
            + re.escape(
                'codecarbon<3.0.0,>=2.0.0; extra == "codecarbon".\nYou can install it with `pip install mteb[codecarbon,audio]`.'
            )
        ),
    ):
        model_meta._check_requirements()


def test_model_meta_auto_install_extras(monkeypatch: pytest.MonkeyPatch):
    """When MTEB_AUTO_INSTALL_EXTRAS is set, missing deps trigger an install attempt."""
    model_meta = mteb.get_model_meta("google/vggish").model_copy(
        update={
            "extra_requirements_groups": ["codecarbon"],
        }
    )
    monkeypatch.setenv("MTEB_AUTO_INSTALL_EXTRAS", "1")

    install_calls: list[tuple[str | None, list[str]]] = []

    def fake_install(name, groups, requirements=()):
        install_calls.append((name, list(groups)))

    monkeypatch.setattr("mteb.models.model_meta._install_extras", fake_install)

    # Install is a no-op in the test, so the deps remain missing and we still raise;
    # the important assertion is that auto-install was attempted with the right groups.
    with pytest.raises(ImportError):
        model_meta._check_requirements()

    assert len(install_calls) == 1
    name, groups = install_calls[0]
    assert name == "google/vggish"
    assert "codecarbon" in groups


def test_model_meta_no_auto_install_by_default(monkeypatch: pytest.MonkeyPatch):
    """Without the env var, no install is attempted and the error is raised directly."""
    model_meta = mteb.get_model_meta("google/vggish").model_copy(
        update={
            "extra_requirements_groups": ["codecarbon"],
        }
    )
    monkeypatch.delenv("MTEB_AUTO_INSTALL_EXTRAS", raising=False)

    def fail_install(name, groups, requirements=()):
        raise AssertionError("install should not be attempted")

    monkeypatch.setattr("mteb.models.model_meta._install_extras", fail_install)

    with pytest.raises(ImportError):
        model_meta._check_requirements()


def test_model_validate_json_resolved():
    """Test that model_validate_json_resolved correctly parses JSON and resolves string loader to callable."""
    original_meta = mteb.get_model_meta("google/siglip-base-patch16-224")
    original_loader = original_meta.loader
    assert original_loader is not None

    meta_dict = original_meta.to_dict()
    assert isinstance(meta_dict["loader"], str)
    assert meta_dict["loader"] == "SiglipModelWrapper"

    json_data = json.dumps(meta_dict)
    parsed_meta = ModelMeta.model_validate_json_resolved(json_data)
    assert parsed_meta.loader == original_loader

    meta_dict["loader"] = "NonExistentModelWrapper"
    json_data_unknown = json.dumps(meta_dict)
    parsed_unknown = ModelMeta.model_validate_json_resolved(json_data_unknown)
    assert parsed_unknown.loader is None


@pytest.mark.parametrize("similarity_fn_name", list(ScoringFunction))
def test_model_meta_json_roundtrip_keeps_similarity_fn_name(
    similarity_fn_name: ScoringFunction,
):
    """The saved `model_meta.json` of a model must load back for every similarity function."""
    meta = ModelMeta.create_empty(
        {
            "name": "org/model",
            "revision": "rev",
            "similarity_fn_name": similarity_fn_name,
        }
    )

    parsed = ModelMeta.model_validate_json_resolved(json.dumps(meta.to_dict()))

    assert parsed.similarity_fn_name is similarity_fn_name


def test_get_model_metas_n_parameters_lower_bound():
    """A lower-only range must filter; it used to be ignored without an upper bound."""
    one_b = 1_000_000_000
    lower_only = mteb.get_model_metas(n_parameters_range=(one_b, None))

    assert lower_only
    assert all(meta.n_parameters >= one_b for meta in lower_only)
    # The same bound with a redundant upper bound already worked, so both must agree.
    with_upper = mteb.get_model_metas(n_parameters_range=(one_b, 10**13))
    assert {meta.name for meta in lower_only} == {meta.name for meta in with_upper}


def test_get_model_metas_n_parameters_upper_bound_unchanged():
    """Upper-only filtering, including how it drops an unknown n_parameters."""
    upper = 10**8
    upper_only = mteb.get_model_metas(n_parameters_range=(None, upper))

    assert upper_only
    assert all(meta.n_parameters is not None for meta in upper_only)
    assert all(meta.n_parameters <= upper for meta in upper_only)


def test_get_model_metas_n_parameters_no_bounds_keeps_everything():
    """(None, None) is documented as "filter is ignored"."""
    assert (
        mteb.get_model_metas(n_parameters_range=(None, None)) == mteb.get_model_metas()
    )


@pytest.mark.parametrize("languages", [["eng"], ["eng-Latn"], ["eng", "fra-Latn"]])
def test_get_model_metas_languages(languages: list[str]):
    models = mteb.get_model_metas(languages=languages)

    assert len(models) > 0
    for model in models:
        assert model.languages is not None
        for lang in languages:
            if "-" in lang:
                assert lang in model.languages
            else:
                assert any(code.split("-")[0] == lang for code in model.languages)


def test_get_model_metas_iso_code_matches_language_script():
    iso_models = {m.name for m in mteb.get_model_metas(languages=["eng"])}
    script_models = {m.name for m in mteb.get_model_metas(languages=["eng-Latn"])}

    assert script_models <= iso_models


def test_get_model_metas_invalid_language():
    with pytest.raises(ValueError, match="Invalid language code"):
        mteb.get_model_metas(languages=["english"])


def test_max_sim_models_are_not_registered_as_dense():
    """MaxSim scoring means multi-vector output, which `model_type=["dense"]` denies.

    Anything keying off `model_type` (e.g. `Video2ImagesWrapper`, which mean-pools one
    embedding per input) will mishandle a model that is mislabelled this way.
    """
    mislabelled = [
        m.name
        for m in mteb.get_model_metas()
        if m.similarity_fn_name == ScoringFunction.MAX_SIM and "dense" in m.model_type
    ]
    assert not mislabelled


def test_model_meta_dtypes_are_named_not_torch_objects() -> None:
    """`ModelMeta` declares load dtypes by name, so metadata stays importable without torch.

    `OutputDType` is a `str` enum, so it resolves through both `getattr(torch, ...)` (the path
    transformers takes for a string dtype) and `OutputDType.get_dtype()`.
    """
    import torch

    meta = mteb.get_model_meta("vidore/colpali-v1.1")
    declared = meta.loader_kwargs["torch_dtype"]

    assert isinstance(declared, OutputDType)
    assert declared.get_dtype() is torch.float16
    assert getattr(torch, declared) is torch.float16


@pytest.mark.parametrize(
    "name", ["model_names", "languages", "frameworks", "model_types", "modalities"]
)
def test_get_model_metas_rejects_single_string(name: str):
    """A single string would be read as a sequence of characters."""
    with pytest.raises(TypeError, match=f"`{name}` must be a list of strings"):
        mteb.get_model_metas(**{name: "text"})


def test_get_benchmarks_rejects_single_string():
    with pytest.raises(TypeError, match="`names` must be a list of strings"):
        mteb.get_benchmarks(names="MTEB(eng, v2)")


def test_get_model_meta_fetch_from_hf_keeps_experiment_kwargs() -> None:
    meta = mteb.get_model_meta(
        "/path/to/local/model",
        fetch_from_hf=True,
        experiment_kwargs={"embed_dim": 256},
    )

    assert meta.experiment_kwargs == {"embed_dim": 256}


def test_model_meta_merge_combines_framework_and_model_type() -> None:
    base = ModelMeta.create_empty(
        {
            "name": "org/model",
            "revision": "rev1",
            "framework": ["Transformers", "PyTorch"],
            "model_type": ["dense"],
            "embed_dim": 768,
        }
    )
    overwrite = ModelMeta.create_empty(
        {
            "name": "org/model",
            "framework": ["Sentence Transformers", "PyTorch"],
            "model_type": ["sparse"],
            "max_tokens": 512,
        }
    )

    merged = base.merge(overwrite)

    assert merged.framework == ["Transformers", "PyTorch", "Sentence Transformers"]
    assert merged.model_type == ["dense", "sparse"]
    assert merged.embed_dim == 768
    assert merged.max_tokens == 512

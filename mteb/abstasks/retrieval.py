from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from datasets import Dataset, DatasetDict, concatenate_datasets

from mteb._create_dataloaders import _retrieval_texts
from mteb._evaluators import RetrievalEvaluator
from mteb._evaluators.retrieval_metrics import make_score_dict
from mteb._ranking import rank_documents
from mteb.models import (
    CrossEncoderProtocol,
    EncoderProtocol,
    SearchCrossEncoderWrapper,
    SearchEncoderWrapper,
    SearchProtocol,
)
from mteb.timing import TimingStack
from mteb.types import (
    PromptType,
)
from mteb.types.statistics import RetrievalDescriptiveStatistics

from ._statistics_calculation import (
    calculate_relevant_docs_statistics,
    calculate_single_input_modality_statistics,
    calculate_top_ranked_statistics,
    compute_black_or_white_image_flags,
)
from .abstask import AbsTask
from .retrieval_dataset_loaders import (
    RetrievalDatasetLoader,
    RetrievalSplitData,
    _combine_queries_with_instructions_datasets,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from typing import Self

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models import (
        MTEBModels,
    )
    from mteb.types import (
        EncodeKwargs,
        HFSubset,
        Modalities,
        QueryDatasetType,
        RelevantDocumentsType,
        RetrievalOutputType,
        ScoresDict,
        TopRankedDocumentsType,
    )

logger = logging.getLogger(__name__)


def _filter_queries_without_positives(
    relevant_docs: RelevantDocumentsType,
    queries: QueryDatasetType,
    top_ranked: TopRankedDocumentsType | None = None,
) -> tuple[RelevantDocumentsType, QueryDatasetType]:
    """Keep split queries with judgments and, for reranking, nonempty candidates."""
    query_ids = set(queries["id"])
    _relevant_docs = {}
    missing_candidates = 0
    for idx in relevant_docs:
        if len(relevant_docs[idx]) == 0:  # no relevant docs
            continue
        if idx not in query_ids:  # not one of this split's queries
            continue
        if top_ranked is not None and not top_ranked.get(idx):
            missing_candidates += 1
            continue
        _relevant_docs[idx] = relevant_docs[idx]

    if missing_candidates:
        logger.warning(
            "Queries excluded from scoring due to missing reranking candidates: %d",
            missing_candidates,
        )
    ids_to_keep = set(_relevant_docs.keys())
    indices = [i for i, id_ in enumerate(queries["id"]) if id_ in ids_to_keep]
    queries = queries.select(indices)

    return _relevant_docs, queries


def _metadata_with_query_prompt(
    metadata: TaskMetadata,
    query_prompt: str,
    query_prompt_type: PromptType | None,
) -> TaskMetadata:
    """Return a copy of `metadata` with only the query prompt overridden."""
    if query_prompt_type is None:
        return metadata.model_copy(update={"prompt": query_prompt})
    base = dict(metadata.prompt) if isinstance(metadata.prompt, dict) else {}
    base[query_prompt_type.value] = query_prompt
    return metadata.model_copy(update={"prompt": base})


def _aggregate_multi_prompt_scores(
    prompt_score_dicts: Sequence[dict[str, Any]],
    prompts: Sequence[str],
    main_score: str,
) -> dict[str, Any]:
    """Aggregate per-prompt retrieval score dicts into mean scores plus prompt-sensitivity spread."""
    aggregated: dict[str, Any] = {}
    first = prompt_score_dicts[0]
    for key, value in first.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            vals = [float(d[key]) for d in prompt_score_dicts if key in d]
            aggregated[key] = float(np.mean(vals))
        else:
            aggregated[key] = value

    if main_score in first:
        main_vals = [float(d[main_score]) for d in prompt_score_dicts]
        prompt_std = float(np.std(main_vals, ddof=1)) if len(main_vals) > 1 else 0.0
        aggregated[f"{main_score}_prompt_std"] = prompt_std
        aggregated[f"{main_score}_prompt_stderr"] = prompt_std / math.sqrt(
            len(main_vals)
        )

    aggregated["scores_per_prompt"] = [
        {"prompt": prompt, **score_dict}
        for prompt, score_dict in zip(prompts, prompt_score_dicts, strict=True)
    ]
    return aggregated


class AbsTaskRetrieval(AbsTask):
    """The class which retrieval tasks inherit from.

    A retrieval task consists of a corpus of documents, a set of queries, and a mapping of which documents are relevant for each query.
    The task is to retrieve the relevant documents for each query. The evaluation is done by indexing the corpus and then searching for each query.
    The retrieved documents are then compared to the relevant documents to calculate the evaluation scores.


    Attributes:
        dataset: A nested dictionary where the first key is the subset (language or "default"),
                 the second key is the split (e.g., "train", "test"), and the value is a RetrievalSplitData object.
        ignore_identical_ids: If True, identical IDs in queries and corpus are ignored during evaluation.
        k_values: A sequence of integers representing the k values for evaluation metrics.
        skip_first_result: If True, the first result is skipped during evaluation
        abstask_prompt: Prompt to use for the task for instruction model if not prompt is provided in TaskMetadata.prompt.
        query_prompt_type: Prompt type the model gets when encoding queries. Set it to `PromptType.document` (or
            `document_prompt_type` to `PromptType.query`) for symmetric tasks, or to `None` to encode without a
            prompt type. Passed to the model's `index` and `search`; cross-encoders ignore it.
        document_prompt_type: Prompt type the model gets when encoding documents. See `query_prompt_type`.
    """

    ignore_identical_ids: bool = False
    abstask_prompt = "Retrieve text based on user query."
    k_values: Sequence[int] = (1, 3, 5, 10, 20, 100, 1000)
    dataset: dict[str, dict[str, RetrievalSplitData]]  # ty: ignore[incompatible-attribute-override]
    _support_cross_encoder: bool = True
    _support_search: bool = True
    _previous_results_model_meta: dict[str, Any] | None = None
    skip_first_result: bool = False
    query_prompt_type: PromptType | None = PromptType.query
    document_prompt_type: PromptType | None = PromptType.document
    query_prompts: Sequence[str] | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.k_values = tuple(sorted(set(self.k_values)))
        self._top_k: int = max(self.k_values)

    def convert_v1_dataset_format_to_v2(
        self,
        num_proc: int | None,
    ) -> None:
        """Convert dataset from v1 (from `self.queries`, `self.document`) format to v2 format (`self.dotaset`)."""
        # check if dataset is `v1` version
        if (
            not hasattr(self, "queries")
            or not hasattr(self, "corpus")
            or not hasattr(self, "relevant_docs")
        ):
            return

        self.dataset = {}

        def _process_split(
            ds_queries: dict[str, Any] | Dataset, ds_corpus: dict[str, Any] | Dataset
        ) -> tuple[Dataset, Dataset]:
            if isinstance(ds_queries, dict):
                queries = Dataset.from_list(
                    [{"id": k, "text": v} for k, v in ds_queries.items()]
                )
            elif isinstance(ds_queries, Dataset):
                queries = ds_queries
            else:
                raise ValueError(f"Can't convert queries of type {type(ds_queries)}")

            if isinstance(ds_corpus, dict):
                corpus = Dataset.from_list(
                    [
                        {
                            "id": k,
                            "text": v if isinstance(v, str) else v["text"],
                            "title": v.get("title", "") if isinstance(v, dict) else "",
                        }
                        for k, v in ds_corpus.items()
                    ]
                )
            elif isinstance(ds_corpus, Dataset):
                corpus = ds_corpus
            else:
                raise ValueError(f"Can't convert corpus of type {type(ds_corpus)}")
            return queries, corpus

        if self.metadata.is_multilingual:
            for subset in self.queries:  # ty: ignore[not-iterable]
                if subset not in self.dataset:
                    self.dataset[subset] = {}
                for split in self.queries[subset]:
                    queries, corpus = _process_split(
                        self.queries[subset][split], self.corpus[subset][split]
                    )
                    if hasattr(self, "instructions"):
                        queries = _combine_queries_with_instructions_datasets(
                            queries, self.instructions[subset][split], num_proc
                        )
                    self.dataset[subset][split] = RetrievalSplitData(
                        queries=queries,
                        corpus=corpus,
                        relevant_docs=self.relevant_docs[subset][split],
                        top_ranked=(
                            self.top_ranked[subset][split]
                            if hasattr(self, "top_ranked")
                            else None
                        ),
                    )
        else:
            subset = "default"
            if subset not in self.dataset:
                self.dataset[subset] = {}
            for split in self.queries:  # ty: ignore[not-iterable]
                queries, corpus = _process_split(
                    self.queries[split], self.corpus[split]
                )
                if hasattr(self, "instructions"):
                    queries = _combine_queries_with_instructions_datasets(
                        queries, self.instructions[split], num_proc
                    )
                self.dataset[subset][split] = RetrievalSplitData(
                    queries=queries,
                    corpus=corpus,
                    relevant_docs=self.relevant_docs[split].copy(),
                    top_ranked=(
                        self.top_ranked[split].copy()
                        if hasattr(self, "top_ranked") and self.top_ranked
                        else None
                    ),
                )

        del self.queries
        del self.corpus
        del self.relevant_docs
        if hasattr(self, "instructions"):
            del self.instructions
        if hasattr(self, "top_ranked"):
            del self.top_ranked

    def load_data(
        self,
        num_proc: int | None = None,
        *,
        timer: TimingStack | None = None,
        **kwargs: Any,
    ) -> None:
        """Load the dataset for the retrieval task."""
        if self.data_loaded:
            return

        self.dataset = {}
        dataset_path = self.metadata.dataset["path"]
        eval_splits = self.eval_splits
        trust_remote_code = self.metadata.dataset.get("trust_remote_code", False)
        revision = self.metadata.dataset["revision"]

        def _process_data(split: str, hf_subset: str = "default") -> None:
            """Helper function to load and process data for a given split and language"""
            logger.debug(
                f"Loading {split} split for {hf_subset} subset of {self.metadata.name}"
            )
            if hf_subset not in self.dataset:
                self.dataset[hf_subset] = {}

            self.dataset[hf_subset][split] = RetrievalDatasetLoader(
                hf_repo=dataset_path,
                revision=revision,
                trust_remote_code=trust_remote_code,
                split=split,
                config=hf_subset,
            ).load(
                num_proc=num_proc,
            )

        timer = timer or TimingStack()
        with timer(
            "Data loading", log_message=f"Loading dataset {self.metadata.name}..."
        ):
            if self.metadata.is_multilingual:
                for lang in self.hf_subsets:
                    for split in eval_splits:
                        _process_data(split, lang)
            else:
                for split in eval_splits:
                    _process_data(split)

        with timer("Dataset transform"):
            self.dataset_transform(num_proc=num_proc)
        self.data_loaded = True

    def _get_content_columns(self) -> dict[str, Modalities]:
        """The corpus and query columns holding the documents, mapped to their modality.

        Retrieval stores each modality in a column named after the modality itself. `text` stands for the text the
        model reads, which for a document includes its optional `title` and for a query its instruction. The corpus
        and the queries are each compared on the modalities the task's category gives them.
        """
        return {modality: modality for modality in self.metadata.modalities}

    def evaluate(
        self,
        model: MTEBModels,
        split: str = "test",
        subsets_to_run: list[HFSubset] | None = None,
        *,
        encode_kwargs: EncodeKwargs,
        prediction_folder: Path | None = None,
        num_proc: int | None = None,
        timer: TimingStack | None = None,
        **kwargs: Any,
    ) -> Mapping[HFSubset, ScoresDict]:
        """Evaluate the model on the retrieval task.

        Args:
            model: Model to evaluate. Model should implement the [SearchProtocol][mteb.models.models_protocols.SearchProtocol]
                or be an [Encoder][mteb.models.models_protocols.EncoderProtocol] or [CrossEncoderProtocol][mteb.models.models_protocols.CrossEncoderProtocol].
            split: Split to evaluate on
            subsets_to_run: Optional list of subsets to evaluate on
            encode_kwargs: Keyword arguments passed to the encoder
            prediction_folder: Folder to save model predictions
            num_proc: Number of processes to use
            timer: A context manager that tracks the timing of evaluation phases.
            **kwargs: Additional keyword arguments passed to the evaluator

        Returns:
            Dictionary mapping subsets to their evaluation scores
        """
        timer = timer or TimingStack()
        if not self.data_loaded:
            self.load_data(num_proc=num_proc, timer=timer)
        # TODO: convert all tasks directly https://github.com/embeddings-benchmark/mteb/issues/2030
        self.convert_v1_dataset_format_to_v2(num_proc=num_proc)

        return super().evaluate(
            model,
            split,
            subsets_to_run,
            encode_kwargs=encode_kwargs,
            prediction_folder=prediction_folder,
            num_proc=num_proc,
            timer=timer,
            **kwargs,
        )

    def _evaluate_subset(
        self,
        model: MTEBModels,
        data_split: RetrievalSplitData,
        *,
        encode_kwargs: EncodeKwargs,
        hf_split: str,
        hf_subset: str,
        prediction_folder: Path | None = None,
        num_proc: int | None = None,
        timer: TimingStack,
        **kwargs: Any,
    ) -> ScoresDict:  # ty: ignore[incompatible-method-override]
        """Evaluate a model on a specific subset of the data.

        Args:
            model: Model to evaluate
            data_split: Data split to evaluate on
            encode_kwargs: Keyword arguments passed to the encoder
            hf_split: Split to evaluate on
            hf_subset: Subset to evaluate on
            prediction_folder: Folder with results prediction
            num_proc: Number of processes to use
            timer: A context manager that tracks the timing of evaluation phases.
            **kwargs: Additional keyword arguments passed to the evaluator

        Returns:
            Dictionary of evaluation scores
        """
        # Keep the original split intact for evaluations with different candidates.
        data_split = data_split.copy()
        data_split["relevant_docs"], data_split["queries"] = (
            _filter_queries_without_positives(
                data_split["relevant_docs"],
                data_split["queries"],
                data_split["top_ranked"],
            )
        )
        if not data_split["relevant_docs"]:
            raise ValueError(
                f"No queries remain for {self.metadata.name} ({hf_subset=}, {hf_split=}) "
                "after filtering empty judgments and missing reranking candidates."
            )
        retriever = RetrievalEvaluator(
            corpus=data_split["corpus"],
            queries=data_split["queries"],
            task_metadata=self.metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            top_ranked=data_split["top_ranked"],
            # Search one extra document for each result dropped at evaluation
            # (the query's own document, the first result), so each query
            # still has `top_k` results after that.
            top_k=(
                self._top_k
                + int(self.ignore_identical_ids)
                + int(self.skip_first_result)
            ),
            timer=timer,
            query_prompt_type=self.query_prompt_type,
            document_prompt_type=self.document_prompt_type,
            **kwargs,
        )

        search_model: SearchProtocol

        if isinstance(model, EncoderProtocol) and not isinstance(model, SearchProtocol):
            search_model = SearchEncoderWrapper(model)
        elif isinstance(model, CrossEncoderProtocol):
            search_model = SearchCrossEncoderWrapper(model)
        elif isinstance(model, SearchProtocol):
            search_model = model
        else:
            raise TypeError(
                f"RetrievalEvaluator expects a SearchInterface, Encoder, or CrossEncoder, got {type(model)}"
            )

        if self.query_prompts is not None:
            return self._evaluate_multi_prompt_subset(
                retriever=retriever,
                search_model=search_model,
                model=model,
                relevant_docs=data_split["relevant_docs"],
                encode_kwargs=encode_kwargs,
                hf_split=hf_split,
                hf_subset=hf_subset,
                prediction_folder=prediction_folder,
                num_proc=num_proc,
                timer=timer,
            )

        results = retriever(
            search_model,
            encode_kwargs=encode_kwargs,
            num_proc=num_proc,
        )

        if prediction_folder:
            self._save_task_predictions(
                results,
                model,
                prediction_folder,
                encode_kwargs=encode_kwargs,
                hf_subset=hf_subset,
                hf_split=hf_split,
            )

        with timer(
            "Scoring",
            split=hf_split,
            subset=hf_subset,
            log_message="Running retrieval task - Evaluating retrieval scores...",
        ):
            score_dict = self._score_retrieval_results(
                retriever=retriever,
                relevant_docs=data_split["relevant_docs"],
                results=results,
                hf_split=hf_split,
                hf_subset=hf_subset,
            )
        logger.info("Running retrieval task - Finished.")
        return score_dict

    def _score_retrieval_results(
        self,
        *,
        retriever: RetrievalEvaluator,
        relevant_docs: RelevantDocumentsType,
        results: RetrievalOutputType,
        hf_split: str,
        hf_subset: str,
    ) -> dict[str, Any]:
        (
            all_scores,
            ndcg,
            _map,
            recall,
            precision,
            naucs,
            mrr,
            naucs_mrr,
            hit_rate,
            classification,
        ) = retriever.evaluate(
            relevant_docs,
            results,
            self.k_values,
            ignore_identical_ids=self.ignore_identical_ids,
            skip_first_result=self.skip_first_result,
        )
        task_specific_scores = self.task_specific_scores(
            all_scores,
            relevant_docs,
            results,
            hf_split=hf_split,
            hf_subset=hf_subset,
        )
        return make_score_dict(
            ndcg=ndcg,
            _map=_map,
            recall=recall,
            precision=precision,
            mrr=mrr,
            naucs=naucs,
            naucs_mrr=naucs_mrr,
            hit_rate=hit_rate,
            task_scores=task_specific_scores,
            classification=classification,
            previous_results_model_meta=self._previous_results_model_meta,
        )

    def _evaluate_multi_prompt_subset(  # noqa: PLR0913
        self,
        *,
        retriever: RetrievalEvaluator,
        search_model: SearchProtocol,
        model: MTEBModels,
        relevant_docs: RelevantDocumentsType,
        encode_kwargs: EncodeKwargs,
        hf_split: str,
        hf_subset: str,
        prediction_folder: Path | None,
        num_proc: int | None,
        timer: TimingStack,
    ) -> ScoresDict:
        prompts = self.query_prompts
        if not prompts:
            raise ValueError("query_prompts must be non-empty when set.")
        query_metadatas = [
            _metadata_with_query_prompt(self.metadata, prompt, self.query_prompt_type)
            for prompt in prompts
        ]
        per_prompt_results = retriever.search_multi_prompt(
            search_model,
            query_metadatas,
            encode_kwargs=encode_kwargs,
            num_proc=num_proc,
        )
        if prediction_folder:
            self._save_task_predictions(
                per_prompt_results[0],
                model,
                prediction_folder,
                encode_kwargs=encode_kwargs,
                hf_subset=hf_subset,
                hf_split=hf_split,
            )
        with timer(
            "Scoring",
            split=hf_split,
            subset=hf_subset,
            log_message="Running retrieval task - Evaluating multi-prompt retrieval scores...",
        ):
            per_prompt_scores = [
                self._score_retrieval_results(
                    retriever=retriever,
                    relevant_docs=relevant_docs,
                    results=prompt_results,
                    hf_split=hf_split,
                    hf_subset=hf_subset,
                )
                for prompt_results in per_prompt_results
            ]
        logger.info("Running multi-prompt retrieval task - Finished.")
        return _aggregate_multi_prompt_scores(
            per_prompt_scores,
            prompts,
            self.metadata.main_score,
        )

    def task_specific_scores(  # noqa: PLR6301
        self,
        scores: dict[str, dict[str, float]],
        qrels: RelevantDocumentsType,
        results: dict[str, dict[str, float]],
        hf_split: str,
        hf_subset: str,
    ) -> dict[str, float]:
        """Calculate task specific scores. Override in subclass if needed.

        Args:
            scores: Dictionary of scores
            qrels: Relevant documents
            results: Retrieval results
            hf_split: Split to evaluate on
            hf_subset: Subset to evaluate on
        """
        return {}

    def _calculate_descriptive_statistics_from_split(  # noqa: PLR0914
        self,
        split: str,
        *,
        hf_subset: str | None = None,
        compute_overall: bool = False,
        num_proc: int | None = None,
    ) -> RetrievalDescriptiveStatistics:
        self.convert_v1_dataset_format_to_v2(num_proc)
        if hf_subset and hf_subset in self.dataset:
            split_data = self.dataset[hf_subset][split]
            queries = split_data["queries"]
            corpus = split_data["corpus"]
            relevant_docs = split_data["relevant_docs"]
            top_ranked = split_data["top_ranked"]
            query_ids = set(queries["id"])
            corpus_id_list = list(corpus["id"])
            corpus_ids = set(corpus_id_list)
        elif compute_overall:
            queries = None
            corpus = None
            relevant_docs = {}
            top_ranked = None
            query_ids = set()
            corpus_id_list = []
            corpus_ids = set()
            for hf_subset in self.metadata.eval_langs:  # noqa: PLR1704
                split_data = self.dataset[hf_subset][split]
                if queries is None:
                    queries = split_data["queries"]
                else:
                    queries = concatenate_datasets([queries, split_data["queries"]])
                if corpus is None:
                    corpus = split_data["corpus"]
                else:
                    corpus = concatenate_datasets([corpus, split_data["corpus"]])

                query_ids.update(
                    f"{split}_{hf_subset}_{query_id}"
                    for query_id in split_data["queries"]["id"]
                )
                prefixed_corpus_ids = [
                    f"{split}_{hf_subset}_{corpus_id}"
                    for corpus_id in split_data["corpus"]["id"]
                ]
                corpus_id_list.extend(prefixed_corpus_ids)
                corpus_ids.update(prefixed_corpus_ids)
                relevant_docs.update(
                    _process_relevant_docs(
                        split_data["relevant_docs"], hf_subset, split
                    )
                )

                if "top_ranked" in split_data and split_data["top_ranked"] is not None:
                    if top_ranked is None:
                        top_ranked = {}
                    top_ranked.update(
                        {
                            f"{split}_{hf_subset}_{qid}": [
                                f"{split}_{hf_subset}_{doc_id}" for doc_id in candidates
                            ]
                            for qid, candidates in split_data["top_ranked"].items()
                        }
                    )
            if queries is None or corpus is None:
                raise ValueError(
                    f"Task '{self.metadata.name}' has no subsets to compute the overall statistics of split '{split}' from."
                )
        else:
            if "default" in self.dataset and split != "default":
                return self._calculate_descriptive_statistics_from_split(
                    split=split, hf_subset="default"
                )
            split_data = self.dataset["default"][split]
            queries = split_data["queries"]
            corpus = split_data["corpus"]
            relevant_docs = split_data["relevant_docs"]
            top_ranked = split_data["top_ranked"]
            query_ids = set(queries["id"])
            corpus_id_list = list(corpus["id"])
            corpus_ids = set(corpus_id_list)

        num_documents = len(corpus)
        num_queries = len(queries)

        if self.metadata.category is None:
            queries_modalities: Sequence[str] = ["text"]
            corpus_modalities: Sequence[str] = ["text"]
        else:
            queries_modalities = self.metadata.get_modalities(
                prompt_type=PromptType.query
            )
            corpus_modalities = self.metadata.get_modalities(
                prompt_type=PromptType.document
            )

        # Build corpus col_inputs — text needs special mapping from the corpus dict format.
        corpus_col_inputs: dict[Modalities, list[Any]] = {}
        if "text" in corpus_modalities:
            corpus_col_inputs["text"] = _retrieval_texts(corpus, PromptType.document)
        if "image" in corpus_modalities:
            corpus_col_inputs["image"] = corpus["image"]
        if "audio" in corpus_modalities:
            corpus_col_inputs["audio"] = corpus["audio"]
        if "video" in corpus_modalities:
            corpus_col_inputs["video"] = corpus["video"]

        # Build queries col_inputs — text may need instruction/conversation transformations.
        queries_col_inputs: dict[Modalities, list[Any]] = {}
        if "text" in queries_modalities:
            queries_col_inputs["text"] = _retrieval_texts(queries, PromptType.query)
        if "image" in queries_modalities:
            queries_col_inputs["image"] = queries["image"]
        if "audio" in queries_modalities:
            queries_col_inputs["audio"] = queries["audio"]
        if "video" in queries_modalities:
            queries_col_inputs["video"] = queries["video"]

        black_or_white_image_flags = (
            compute_black_or_white_image_flags(
                corpus_col_inputs["image"], max_workers=num_proc
            )
            if "image" in corpus_col_inputs
            else None
        )
        black_or_white_doc_ids = (
            {
                doc_id
                for doc_id, is_black_or_white in zip(
                    corpus_id_list, black_or_white_image_flags, strict=True
                )
                if is_black_or_white
            }
            if black_or_white_image_flags is not None
            else None
        )

        corpus_stats = calculate_single_input_modality_statistics(
            corpus_col_inputs,
            image_black_or_white_flags=black_or_white_image_flags,
            max_workers=num_proc,
        )
        queries_stats = calculate_single_input_modality_statistics(
            queries_col_inputs, max_workers=num_proc
        )

        number_of_characters = sum(
            stat["total_text_length"]
            for stat in [
                corpus_stats["text_statistics"],
                queries_stats["text_statistics"],
            ]
            if stat is not None
        )

        relevant_docs_statistics = calculate_relevant_docs_statistics(
            relevant_docs, query_ids, corpus_ids, black_or_white_doc_ids
        )
        top_ranked_statistics = (
            calculate_top_ranked_statistics(top_ranked, query_ids, relevant_docs)
            if top_ranked is not None and query_ids
            else None
        )

        return RetrievalDescriptiveStatistics(
            num_samples=num_documents + num_queries,
            num_queries=num_queries,
            num_documents=num_documents,
            number_of_characters=number_of_characters,
            documents_text_statistics=corpus_stats["text_statistics"],
            documents_image_statistics=corpus_stats["image_statistics"],
            documents_audio_statistics=corpus_stats["audio_statistics"],
            documents_video_statistics=corpus_stats["video_statistics"],
            queries_text_statistics=queries_stats["text_statistics"],
            queries_image_statistics=queries_stats["image_statistics"],
            queries_audio_statistics=queries_stats["audio_statistics"],
            queries_video_statistics=queries_stats["video_statistics"],
            relevant_docs_statistics=relevant_docs_statistics,
            top_ranked_statistics=top_ranked_statistics,
        )

    def _push_dataset_to_hub(
        self,
        repo_name: str,
        num_proc: int | None = None,
        **kwargs: Any,
    ) -> None:
        self.convert_v1_dataset_format_to_v2(num_proc)

        def _push_section(
            data: dict[str, RetrievalSplitData],
            subset_item: Literal["corpus", "queries", "relevant_docs", "top_ranked"],
            hf_subset_name: str,
            converter: Callable[[Any, Any], dict[str, Any]] | None = None,
        ) -> None:
            """Helper function to push dataset

            Args:
                data: Dataset with all items
                subset_item: Select which part to take. E. g. corpus, queries etc
                hf_subset_name: Name of the current item on HF
                converter: Function to convert dict to datasets format
            """
            sections = DatasetDict()
            for split, split_data in data.items():
                subset_data = split_data.get(subset_item)
                # skip empty instructions and top ranked
                if subset_data is None:
                    continue
                if isinstance(subset_data, Dataset):
                    sections[split] = subset_data
                elif converter is not None:
                    sections[split] = Dataset.from_list(
                        [converter(idx, item) for idx, item in subset_data.items()]
                    )
                else:
                    raise ValueError(
                        f"Unexpected subset item type {subset_item} without converter"
                    )
            if len(sections) > 0:
                sections.push_to_hub(
                    repo_name,
                    hf_subset_name,
                    commit_message=f"Add {hf_subset_name}-{subset_item}",
                    num_proc=num_proc,
                    **kwargs,
                )

        for subset in self.dataset:
            logger.info(f"Converting {subset} of {self.metadata.name}")
            _push_section(
                self.dataset[subset],
                "queries",
                f"{subset}-queries" if subset != "default" else "queries",
            )
            _push_section(
                self.dataset[subset],
                "corpus",
                f"{subset}-corpus" if subset != "default" else "corpus",
            )
            # Handle relevant_docs separately since one entry expands to multiple records.
            relevant_sections = DatasetDict()
            for split, values in self.dataset[subset].items():
                relevant_docs = values["relevant_docs"]
                entries = []
                for query_id, docs in relevant_docs.items():
                    for doc_id, score in docs.items():
                        entries.append(
                            {
                                "query-id": query_id,
                                "corpus-id": doc_id,
                                "score": score,
                            }
                        )
                relevant_sections[split] = Dataset.from_list(entries)
            relevant_sections.push_to_hub(
                repo_name,
                f"{subset}-qrels" if subset != "default" else "qrels",
                commit_message=f"Add {subset}-qrels",
                num_proc=num_proc,
                **kwargs,
            )

            _push_section(
                self.dataset[subset],
                "top_ranked",
                f"{subset}-top_ranked" if subset != "default" else "top_ranked",
                lambda idx, docs: {"query-id": idx, "corpus-ids": docs},
            )

    def convert_to_reranking(
        self,
        top_ranked_path: str | Path,
        top_k: int = 10,
    ) -> Self:
        """Converts a reranking task to re-ranking by loading predictions from previous model run where the `prediction_folder` was specified.

        Args:
            top_ranked_path: Path to a prediction file or a folder containing exactly one matching file for this task, including subfolders.
            top_k: Number of results to load.

        Returns:
            The current task reformulated as a reranking task

        Raises:
            FileNotFoundError: If the specified path does not exist.
            ValueError: If the loaded top ranked results are not in the expected format.
        """
        self._top_k = top_k

        top_ranked_path = Path(top_ranked_path)
        if top_ranked_path.is_dir():
            top_ranked_path = self._predictions_path(top_ranked_path)

        if not top_ranked_path.exists():
            raise FileNotFoundError(
                f"Can't find previous results for this task. File {top_ranked_path} does not exist."
            )

        with top_ranked_path.open("r", encoding="utf-8") as previous_results_file:
            previous_results = json.load(previous_results_file)

        if not self.data_loaded:
            self.load_data()

        # `top_k` is included so that the cache can tell reranking depths apart
        self._previous_results_model_meta = {
            **previous_results["mteb_model_meta"],
            "top_k": top_k,
        }

        # The first result is dropped after reranking, when the order may change.
        candidate_limit = top_k + int(self.skip_first_result)
        for subset in self.dataset:
            for split in self.dataset[subset]:
                top_ranked: RetrievalOutputType = previous_results[subset][split]
                if not isinstance(top_ranked, dict):
                    raise ValueError("Previous top ranked results is not a dictionary.")

                top_k_sorted = defaultdict(list)
                for query_id, values in top_ranked.items():
                    # scoring drops a query's own id, so it must not take a slot here
                    candidates = values
                    if self.ignore_identical_ids:
                        candidates = {k: v for k, v in values.items() if k != query_id}
                    top_k_sorted[query_id] = [
                        doc_id
                        for doc_id, _ in rank_documents(
                            candidates.items(), candidate_limit
                        )
                    ]

                self.dataset[subset][split]["top_ranked"] = top_k_sorted
        return self


def _process_relevant_docs(
    collection: Mapping[str, Mapping[str, int]],
    hf_subset: str,
    split: str,
) -> dict[str, dict[str, int]]:
    """Collections can contain overlapping ids in different splits. Prepend split and subset to avoid this

    Returns:
        A new collection with split and subset prepended to ids
    """
    return_collection = {}
    for query_id, relevant in collection.items():
        return_collection[f"{split}_{hf_subset}_{query_id}"] = {
            f"{split}_{hf_subset}_{doc_id}": value for doc_id, value in relevant.items()
        }
    return return_collection

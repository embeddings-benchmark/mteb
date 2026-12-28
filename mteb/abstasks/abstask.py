from __future__ import annotations

import json
import logging
import random
import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from copy import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import huggingface_hub
import numpy as np
import yaml
from datasets import ClassLabel, Dataset, DatasetDict, Value, load_dataset
from sklearn.preprocessing import MultiLabelBinarizer
from tqdm.auto import tqdm

from mteb._hf_integration.eval_model import HFEvalMeta, HFEvalTaskConfig
from mteb._hf_integration.hf_hub_utils import _get_file_on_hub
from mteb._log_once import LogOnce
from mteb._reject_str import _reject_str
from mteb._set_seed import _set_seed
from mteb.languages import LanguageScripts
from mteb.models import (
    CrossEncoderProtocol,
    EncoderProtocol,
    SearchProtocol,
)
from mteb.timing import TimingStack

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from typing import Self

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models import (
        MTEBModels,
    )
    from mteb.types import (
        EncodeKwargs,
        HFSubset,
        ISOLanguage,
        ISOLanguageScript,
        ISOScript,
        Modalities,
        ScoresDict,
    )
    from mteb.types.statistics import DescriptiveStatistics, SplitDescriptiveStatistics


logger = logging.getLogger(__name__)
log_once = LogOnce(logger)


def _multilabel_subsampling(
    dataset_dict: DatasetDict,
    seed: int,
    splits: Sequence[str] = ("test",),
    label: str = "label",
    n_samples: int = 2048,
) -> DatasetDict:
    """Multilabel subsampling the dataset with stratification by the supplied label.

    Args:
        dataset_dict: the DatasetDict object.
        seed: the random seed.
        splits: the splits of the dataset.
        label: the label with which the stratified sampling is based on.
        n_samples: Optional, number of samples to subsample. Default is max_n_samples.

    Returns:
        A subsampled DatasetDict object.
    """
    from ._stratification import _iterative_train_test_split

    for split in splits:
        n_split = len(dataset_dict[split])
        x_np = np.arange(n_split).reshape((-1, 1))
        binarizer = MultiLabelBinarizer()
        labels_np = binarizer.fit_transform(dataset_dict[split][label])
        _, test_idx = _iterative_train_test_split(
            x_np, labels_np, test_size=n_samples / n_split, random_state=seed
        )
        dataset_dict.update({split: dataset_dict[split].select(test_idx)})
    return dataset_dict


def _pair_content_columns(
    columns: tuple[str | Mapping[str, Modalities], str | Mapping[str, Modalities]],
    modalities: list[Modalities],
) -> dict[str, Modalities]:
    """The content columns of a task comparing two inputs, mapped to the modality of each.

    An input is either a single column, whose modality is then the task's only one, or already a mapping from
    column to modality. A plain column name on a task with several modalities is ambiguous, so nothing is returned
    in that case and the caller reports the task as not declaring its columns.
    """
    resolved: dict[str, Modalities] = {}
    for column in columns:
        if isinstance(column, str):
            if len(modalities) != 1:
                return {}
            resolved[column] = modalities[0]
        else:
            resolved.update(column)
    return resolved


def _input_column_modalities(
    column: str | Mapping[str, Modalities], modalities: list[Modalities]
) -> Mapping[str, Modalities]:
    """The columns of one input of a task comparing two, mapped to the modality of each.

    Raises:
        ValueError: If `column` is a plain column name on a task with several modalities, which is ambiguous.
    """
    if not isinstance(column, str):
        return column
    if len(modalities) != 1:
        raise ValueError(
            f"The input column '{column}' needs a mapping to its modality, as the task has several: {modalities}."
        )
    return {column: modalities[0]}


class AbsTask(ABC):  # noqa: PLR0904
    """The abstract class for the tasks. All tasks in `mteb` inherit from this class.

    Attributes:
        metadata: The metadata describing the task
        dataset: The dataset represented as a dictionary on the form {"hf subset": {"split": Dataset}} where "split" is the dataset split (e.g. "test")
            and Dataset is a datasets.Dataset object. "hf subset" is the data subset on Huggingface typically used to denote the language e.g.
            datasets.load_dataset("data", "en"). If the dataset does not have a subset this is simply "default".
        seed: The random seed used for reproducibility.
        hf_subsets: The list of Huggingface subsets to use.
        data_loaded: Denotes if the dataset is loaded or not. This is used to avoid loading the dataset multiple times.
        abstask_prompt: Prompt to use for the task for instruction model if not prompt is provided in TaskMetadata.prompt.
        fast_loading: **Deprecated**. Denotes if the task should be loaded using the fast loading method.
            This is only possible if the dataset have a "default" config. We don't recommend to use this method, and suggest to use different subsets for loading datasets.
            This was used only for historical reasons and will be removed in the future.
        compute_uncertainty: Opt-in flag to compute per-metric uncertainty statistics
            (standard error, confidence intervals, and across-experiment standard deviation
            where applicable) alongside point estimates. Defaults to `False` for backward
            compatibility.
        uncertainty_n_bootstrap: Number of nonparametric bootstrap resamples for single-pass
            tasks when `compute_uncertainty=True`. Defaults to `1000`.
        uncertainty_confidence_level: Two-sided confidence interval level strictly in `(0, 1)`
            when `compute_uncertainty=True`. Defaults to `0.95`.
    """

    metadata: TaskMetadata
    abstask_prompt: str
    _eval_splits: Sequence[str] | None = None
    dataset: dict[HFSubset, DatasetDict] | None = None
    data_loaded: bool = False
    hf_subsets: list[HFSubset]
    fast_loading: bool = False
    compute_uncertainty: bool = False
    uncertainty_n_bootstrap: int = 1000
    uncertainty_confidence_level: float = 0.95

    _support_cross_encoder: bool = False
    _support_search: bool = False

    def __init__(
        self,
        seed: int = 42,
        *,
        compute_uncertainty: bool | None = None,
        uncertainty_n_bootstrap: int | None = None,
        uncertainty_confidence_level: float | None = None,
        **kwargs: Any,
    ) -> None:
        """The init function. This is called primarily to set the seed.

        Args:
            seed: An integer seed.
            compute_uncertainty: Optional override for `self.compute_uncertainty`.
            uncertainty_n_bootstrap: Optional override for `self.uncertainty_n_bootstrap`.
            uncertainty_confidence_level: Optional override for `self.uncertainty_confidence_level`.
            kwargs: arguments passed to subclasses.
        """
        self.seed = seed
        if compute_uncertainty is not None:
            self.compute_uncertainty = compute_uncertainty
        if uncertainty_n_bootstrap is not None:
            self.uncertainty_n_bootstrap = uncertainty_n_bootstrap
        if uncertainty_confidence_level is not None:
            self.uncertainty_confidence_level = uncertainty_confidence_level
        if (
            self.compute_uncertainty
            or uncertainty_n_bootstrap is not None
            or uncertainty_confidence_level is not None
        ):
            from ._uncertainty import validate_uncertainty_params

            validate_uncertainty_params(
                n_bootstrap=self.uncertainty_n_bootstrap,
                confidence_level=self.uncertainty_confidence_level,
            )
        self.rng_state, self.np_rng = _set_seed(seed)
        self.hf_subsets = self.metadata.hf_subsets

        if self.metadata.is_beta:
            msg = f"The task '{self.metadata.name}' is currently in beta. This means that the dataset is still being tested and may be subject to changes. This means that the scores of this dataset is liable to change and should be used with caution."
            logger.warning(msg)
            warnings.warn(msg, stacklevel=2)

    def check_if_dataset_is_superseded(self) -> None:
        """Check if the dataset is superseded by a newer version."""
        if self.superseded_by:
            msg = f"The task '{self.metadata.name}' is superseded by '{self.superseded_by}'. We recommend using the newer version of the task unless you are running a specific benchmark. See `get_task('{self.superseded_by}').metadata.description` to get a description of the task and changes."
            logger.warning(msg)
            warnings.warn(msg, stacklevel=2)

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:  # noqa: B027 -- optional hook, deliberately not abstract
        """A transform operations applied to the dataset after loading.

        This method is useful when the dataset from Huggingface is not in an `mteb` compatible format.
        Override this method if your dataset requires additional transformation.

        Args:
            num_proc: Number of processes to use for the transformation.
            kwargs: Additional keyword arguments passed to the load_dataset function. Keep for forward compatibility.
        """

    def _reset_rng(self) -> None:
        """Reset task sampling before each subset and split.

        Evaluation samples must not depend on earlier evaluations, subset order,
        or subsets skipped when resuming. Leave global and model RNGs untouched.
        """
        self.rng_state = random.Random(self.seed)
        self.np_rng = np.random.default_rng(self.seed)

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
        """Evaluates an MTEB compatible model on the task.

        Args:
            model: MTEB compatible model. Implements a encode(sentences) method, that encodes sentences and returns an array of embeddings
            split: Which split (e.g. *"test"*) to be used.
            subsets_to_run: List of huggingface subsets (HFSubsets) to evaluate. If None, all subsets are evaluated.
            encode_kwargs: Additional keyword arguments that are passed to the model's `encode` method.
            prediction_folder: Folder to save model predictions
            num_proc: Number of processes to use for loading the dataset or processing.
            timer: A context manager that tracks the timing of evaluation phases.
            kwargs: Additional keyword arguments that are passed to the _evaluate_subset method.

        Returns:
            A dictionary with the scores for each subset.

        Raises:
            TypeError: If the model is a CrossEncoder and the task does not support CrossEncoders.
            TypeError: If the model is a SearchProtocol and the task does not support Search.
        """
        timer = timer or TimingStack()
        if isinstance(model, CrossEncoderProtocol) and not self._support_cross_encoder:
            raise TypeError(
                f"Model {model} is a CrossEncoder, but this task {self.metadata.name} does not support CrossEncoders. "
                "Please use a Encoder model instead."
            )

        # encoders might implement search protocols
        if (
            isinstance(model, SearchProtocol)
            and not isinstance(model, EncoderProtocol)
            and not self._support_search
        ):
            raise TypeError(
                f"Model {model} is a SearchProtocol, but this task {self.metadata.name} does not support Search. "
                "Please use a Encoder model instead."
            )

        if not self.data_loaded:
            num_phases_before = len(timer.phases)
            start_load = time.monotonic()
            self.load_data(num_proc=num_proc, timer=timer)
            # If load_data did not record its own timing phases, add a fallback "Data loading" phase
            # using the outer timing measured around the load_data call.
            if len(timer.phases) == num_phases_before:
                timer.add_phase(
                    "Data loading", start_load, time.monotonic(), split="", subset=""
                )

        self.dataset = cast("dict[HFSubset, DatasetDict]", self.dataset)

        scores = {}
        if self.hf_subsets is None:
            hf_subsets = list(self.dataset.keys())
        else:
            hf_subsets = copy(self.hf_subsets)

        if subsets_to_run is not None:  # allow overwrites of pre-filtering
            hf_subsets = [s for s in hf_subsets if s in subsets_to_run]

        for hf_subset in hf_subsets:
            logger.info(
                f"Running task {self.metadata.name} ({split=}, {hf_subset=})..."
            )
            if hf_subset not in self.dataset and hf_subset == "default":
                # monolingual tasks store a DatasetDict keyed by split directly
                data_split = cast("Dataset", self.dataset[split])
            else:
                data_split = self.dataset[hf_subset][split]
            scores[hf_subset] = self._evaluate_subset(
                model,
                data_split,
                hf_split=split,
                hf_subset=hf_subset,
                encode_kwargs=encode_kwargs,
                prediction_folder=prediction_folder,
                num_proc=num_proc,
                timer=timer,
                **kwargs,
            )
            self._add_main_score(scores[hf_subset])
        return scores

    @abstractmethod
    def _evaluate_subset(
        self,
        model: MTEBModels,
        data_split: Dataset,
        *,
        hf_split: str,
        hf_subset: str,
        encode_kwargs: EncodeKwargs,
        prediction_folder: Path | None = None,
        num_proc: int | None = None,
        timer: TimingStack,
        **kwargs: Any,
    ) -> ScoresDict:
        raise NotImplementedError(
            "If you are using the default evaluate method, you must implement _evaluate_subset method."
        )

    def _save_task_predictions(
        self,
        predictions: Mapping[str, Any] | list[Any],
        model: MTEBModels,
        prediction_folder: Path,
        hf_split: str,
        hf_subset: str,
        *,
        encode_kwargs: EncodeKwargs,
    ) -> None:
        """Saves the predictions of the model on the task to a json file.

        Args:
            predictions: Dictionary containing the predictions.
            model: The model used to generate the predictions.
            prediction_folder: The folder to save the predictions to.
            hf_split: The split of the dataset (e.g. "test").
            encode_kwargs: Encoding options used to identify the experiment.
            hf_subset: The subset of the dataset (e.g. "en").
        """
        meta = model.mteb_model_meta
        experiment_name = meta._with_encode_kwargs(encode_kwargs).experiment_name
        model_name = meta.model_name_as_path() if meta.name else "unknown_model"
        revision = (meta.revision or "no_revision_available").replace("/", "__")
        if model_name in {".", ".."} or revision in {".", ".."}:
            raise ValueError("Invalid model name or revision for prediction folder")
        folder = prediction_folder / model_name / revision
        current_model_meta = {"model_name": meta.name, "revision": meta.revision}
        if experiment_name:
            folder = folder / "experiments" / experiment_name
            current_model_meta["experiment_name"] = experiment_name

        folder.mkdir(parents=True, exist_ok=True)
        predictions_path = folder / self.prediction_file_name
        existing_results: dict[str, Any] = {"mteb_model_meta": current_model_meta}
        if predictions_path.exists():
            with predictions_path.open("r", encoding="utf-8") as predictions_file:
                loaded_results = json.load(predictions_file)
            if loaded_results.get("mteb_model_meta") == current_model_meta:
                existing_results = loaded_results
            else:
                logger.warning(
                    "Overwriting existing predictions at %s: stored model %s does not match current model %s.",
                    predictions_path,
                    loaded_results.get("mteb_model_meta"),
                    current_model_meta,
                )

        if hf_subset not in existing_results:
            existing_results[hf_subset] = {}

        existing_results[hf_subset][hf_split] = predictions
        with predictions_path.open("w", encoding="utf-8") as predictions_file:
            json.dump(existing_results, predictions_file)

    def _predictions_path(
        self,
        output_folder: Path | str,
    ) -> Path:
        """Find a unique prediction file in a run directory or prediction root."""
        folder = Path(output_folder)
        matches = list(folder.rglob(self.prediction_file_name))
        if len(matches) > 1:
            raise ValueError(
                f"Multiple predictions for {self.metadata.name} in {folder}. "
                "Pass the specific prediction file to convert_to_reranking()."
            )
        return matches[0] if matches else folder / self.prediction_file_name

    @property
    def prediction_file_name(self) -> str:
        """The name of the prediction file in format {task_name}_predictions.json"""
        return f"{self.metadata.name}_predictions.json"

    @staticmethod
    def stratified_subsampling(
        dataset_dict: DatasetDict,
        seed: int,
        splits: Sequence[str] = ("test",),
        label: str = "label",
        n_samples: int = 2048,
    ) -> DatasetDict:
        """Subsamples the dataset with stratification by the supplied label.

        Args:
            dataset_dict: the DatasetDict object.
            seed: the random seed.
            splits: the splits of the dataset.
            label: the label with which the stratified sampling is based on.
            n_samples: Optional, number of samples to subsample. Default is max_n_samples.

        Returns:
            A subsampled DatasetDict object.
        """
        # Can only do this if the label column is of ClassLabel.
        if not isinstance(dataset_dict[splits[0]].features[label], ClassLabel):
            first = dataset_dict[splits[0]][label][0]
            if isinstance(first, Sequence) and not isinstance(first, str):
                return _multilabel_subsampling(
                    dataset_dict, seed, splits, label, n_samples
                )
            # Encode all splits with one label set. DatasetDict.class_encode_column
            # encodes each split on its own, so a label missing from one split
            # shifts the ids of the labels after it. Names are sorted as strings,
            # like class_encode_column, so unaffected tasks keep the same ids.
            names = sorted(
                {
                    str(x)
                    for ds in dataset_dict.values()
                    for x in ds[label]
                    if x is not None
                }
            )
            dataset_dict = dataset_dict.cast_column(label, Value("string")).cast_column(
                label, ClassLabel(names=names)
            )

        for split in splits:
            if n_samples >= len(dataset_dict[split]):
                logger.debug(
                    f"Subsampling not needed for split {split}, as n_samples is equal or greater than the number of samples."
                )
                continue
            dataset_dict.update(
                {
                    split: dataset_dict[split].train_test_split(
                        test_size=n_samples, seed=seed, stratify_by_column=label
                    )["test"]
                }
            )  # only take the specified test split.
        return dataset_dict

    def load_data(
        self,
        num_proc: int | None = None,
        *,
        timer: TimingStack | None = None,
        **kwargs: Any,
    ) -> None:
        """Loads dataset from HuggingFace hub

        This is the main loading function for Task. Do not overwrite this, instead we recommend using `dataset_transform`, which is called after the
        dataset is loaded using `datasets.load_dataset`.

        Args:
            num_proc: Number of processes to use for loading the dataset.
            timer: A context manager that tracks the timing of evaluation phases.
            kwargs: Additional keyword arguments passed to the load_dataset function. Keep for forward compatibility.
        """
        if self.data_loaded:
            return

        timer = timer or TimingStack()
        with timer(
            "Data loading", log_message=f"Loading dataset {self.metadata.name}..."
        ):
            if self.metadata.is_multilingual:
                if self.fast_loading:
                    self.fast_load()
                else:
                    self.dataset = {}
                    for hf_subset in self.hf_subsets:
                        self.dataset[hf_subset] = load_dataset(
                            name=hf_subset,
                            **self.metadata.dataset,
                            num_proc=num_proc,
                        )  # ty: ignore[no-matching-overload]
            else:
                # some of monolingual datasets explicitly adding the split name to the dataset name
                self.dataset = load_dataset(**self.metadata.dataset, num_proc=num_proc)  # ty: ignore[invalid-assignment]

        with timer("Dataset transform"):
            self.dataset_transform(num_proc=num_proc)
        self.data_loaded = True

    def fast_load(self) -> None:
        """**Deprecated**. Load all subsets at once, then group by language. Using fast loading has two requirements:

        - Each row in the dataset should have a 'lang' feature giving the corresponding language/language pair
        - The datasets must have a 'default' config that loads all the subsets of the dataset (see more [here](https://huggingface.co/docs/datasets/en/repository_structure#configurations))
        """
        self.dataset = {}
        merged_dataset = load_dataset(**self.metadata.dataset)  # load "default" subset
        for split in merged_dataset:
            df_split = merged_dataset[split].to_polars()
            df_grouped = dict(df_split.group_by(["lang"]))
            for lang in set(df_split["lang"].unique()) & set(self.hf_subsets):
                self.dataset.setdefault(lang, {})  # ty: ignore[no-matching-overload]
                self.dataset[lang][split] = Dataset.from_polars(
                    df_grouped[(lang,)].drop("lang")
                )  # Remove lang column and convert back to HF datasets, not strictly necessary but better for compatibility
        for lang, subset in self.dataset.items():
            self.dataset[lang] = DatasetDict(subset)

    def calculate_descriptive_statistics(
        self,
        overwrite_results: bool = False,
        num_proc: int | None = None,
    ) -> dict[str, DescriptiveStatistics]:
        """Calculates descriptive statistics from the dataset.

        Args:
            overwrite_results: Whether to recalculate and overwrite existing results.
                If False and results already exist, the cached results will be loaded instead.
                Use True to force recalculation.
            num_proc: Number of processes to use for loading the dataset and for parallel hash computation
                across image/audio/video modalities.

        Returns:
            A dictionary containing descriptive statistics for each split.

        Examples:
            >>> task = get_task("STS12")
            >>> # Calculate desc. stats if not already calculated
            >>> stats = task.calculate_descriptive_statistics()
            >>> # Force recalculation
            >>> stats = task.calculate_descriptive_statistics(overwrite_results=True)
        """
        from mteb.abstasks import AbsTaskClassification

        existing_stats = self.metadata.descriptive_stats

        if existing_stats is not None and not overwrite_results:
            logger.info(
                f"Loaded metadata descriptive statistics from cache for task '{self.metadata.name}'. "
                "To recalculate statistics, use calculate_descriptive_statistics(overwrite_results=True)."
            )
            return existing_stats

        if not self.data_loaded:
            self.load_data(num_proc=num_proc)

        descriptive_stats: dict[str, DescriptiveStatistics] = {}
        hf_subset_stat: Literal["hf_subset_descriptive_stats"] = (
            "hf_subset_descriptive_stats"
        )
        eval_splits = list(self.metadata.eval_splits)
        if (
            isinstance(self, AbsTaskClassification)
            and self.train_split not in eval_splits
        ):
            eval_splits.append(self.train_split)

        pbar_split = tqdm(eval_splits, desc="Processing Splits...")
        for split in pbar_split:
            pbar_split.set_postfix_str(f"Split: {split}")
            logger.info(f"Processing metadata for split {split}")
            if self.metadata.is_multilingual:
                overall_details = self._calculate_descriptive_statistics_from_split(
                    split, compute_overall=True, num_proc=num_proc
                )
                descriptive_stats[split] = {**overall_details, hf_subset_stat: {}}

                pbar_subsets = tqdm(
                    self.metadata.hf_subsets,
                    desc="Processing Languages...",
                )
                for hf_subset in pbar_subsets:
                    pbar_subsets.set_postfix_str(f"Huggingface subset: {hf_subset}")
                    logger.info(f"Processing metadata for subset {hf_subset}")
                    split_details = self._calculate_descriptive_statistics_from_split(
                        split, hf_subset=hf_subset, num_proc=num_proc
                    )
                    descriptive_stats[split][hf_subset_stat][hf_subset] = split_details
            else:
                split_details = self._calculate_descriptive_statistics_from_split(
                    split, num_proc=num_proc
                )
                # mypy wants the multilingual-only key spelled out even though it is NotRequired
                descriptive_stats[split] = {**split_details}  # type: ignore[typeddict-item]

        stat_path = self.metadata.descriptive_stat_path
        if not stat_path.parent.exists():
            stat_path.parent.mkdir(parents=True, exist_ok=True)
        with stat_path.open("w", encoding="utf-8") as f:
            json.dump(descriptive_stats, f, indent=4)

        return descriptive_stats

    def calculate_metadata_metrics(
        self, overwrite_results: bool = False
    ) -> dict[str, DescriptiveStatistics]:
        """Old name of `calculate_descriptive_statistics`, kept for backward compatibility."""
        return self.calculate_descriptive_statistics(
            overwrite_results=overwrite_results
        )

    @abstractmethod
    def _calculate_descriptive_statistics_from_split(
        self,
        split: str,
        *,
        hf_subset: str | None = None,
        compute_overall: bool = False,
        num_proc: int | None = None,
    ) -> SplitDescriptiveStatistics:
        raise NotImplementedError

    @property
    def languages(self) -> list[ISOLanguage]:
        """The languages of the task."""
        return sorted({code.split("-")[0] for code in self.bcp47_codes})

    @property
    def bcp47_codes(self) -> list[ISOLanguageScript]:
        """The language scripts of the task."""
        if self.hf_subsets:
            eval_langs = self.metadata.hf_subsets_to_langscripts
            languages = []

            for lang in self.hf_subsets:
                for langscript in eval_langs[lang]:
                    languages.append(langscript)

            return sorted(set(languages))

        return self.metadata.bcp47_codes

    def filter_eval_splits(self, eval_splits: Sequence[str] | None) -> Self:
        """Filter the evaluation splits of the task.

        Args:
            eval_splits: A list of evaluation splits to keep. Splits that are not evaluation splits of the task are
                ignored. If None, all splits are kept.

        Returns:
            The filtered task

        Raises:
            TypeError: If `eval_splits` is a single string.
            ValueError: If none of the splits are evaluation splits of the task.
        """
        _reject_str(eval_splits=eval_splits)
        if not eval_splits:
            self._eval_splits = None
            return self

        splits_to_keep = [
            split for split in eval_splits if split in self.metadata.eval_splits
        ]
        if not splits_to_keep:
            raise ValueError(
                f"None of the splits {list(eval_splits)} are evaluation splits of {self.metadata.name} "
                f"({list(self.metadata.eval_splits)})."
            )
        self._eval_splits = splits_to_keep
        return self

    def filter_languages(
        self,
        languages: Sequence[ISOLanguage | ISOLanguageScript] | None,
        script: Sequence[ISOScript] | None = None,
        hf_subsets: Sequence[HFSubset] | None = None,
        exclusive_language_filter: bool = False,
    ) -> Self:
        """Filter the languages of the task.

        Args:
            languages: list of languages to filter the task by can be either a 3-letter language code (e.g. "eng") or also include the script
                (e.g. "eng-Latn")
            script: A list of scripts to filter the task by. Cannot be combined with a language code that includes a script (e.g. "eng-Latn").
                If None, all scripts are included, otherwise the intersection of the language and script will be used.
            hf_subsets: A list of huggingface subsets to filter on. This is useful if a dataset have multiple subsets containing the desired language,
                but you only want to test on one. An example is STS22 which e.g. have both "en" and "de-en" which both contains English.
            exclusive_language_filter: Some datasets contains more than one language e.g. for STS22 the subset "de-en" contain eng and deu. If
                exclusive_language_filter is set to False both of these will be kept, but if set to True only those that contains all the languages
                specified will be kept.

        Returns:
            The filtered task
        """
        _reject_str(languages=languages, script=script, hf_subsets=hf_subsets)
        if exclusive_language_filter and not languages:
            warnings.warn(
                "`exclusive_language_filter` has no effect without `languages` and will be ignored.",
                UserWarning,
                stacklevel=2,
            )
            exclusive_language_filter = False

        lang_scripts = LanguageScripts.from_languages_and_scripts(languages, script)

        subsets_to_keep = []

        for hf_subset, langs in self.metadata.hf_subsets_to_langscripts.items():
            if (hf_subsets is not None) and (hf_subset not in hf_subsets):
                continue
            if exclusive_language_filter is False:
                for langscript in langs:
                    if lang_scripts.contains_langscript(langscript) and (
                        not script
                        or lang_scripts.contains_langscript_script(langscript)
                    ):
                        subsets_to_keep.append(hf_subset)
                        break

            if (
                exclusive_language_filter is True
                and all(lang_scripts.contains_langscript(ls) for ls in langs)
                and (
                    not script
                    or all(lang_scripts.contains_langscript_script(ls) for ls in langs)
                )
            ):
                subsets_to_keep.append(hf_subset)

        if len(subsets_to_keep) == 0:
            raise ValueError(
                f"No subsets were found for {self.metadata.name} with filters: language code {languages}, script {script}, hf subsets {hf_subsets}."
            )

        self.hf_subsets = subsets_to_keep
        return self

    def _get_content_columns(self) -> dict[str, Modalities]:  # noqa: PLR6301
        """The dataset columns holding the task's content, mapped to the modality of that content.

        This is what the filters in `mteb.data_cleaning` compare samples on. Subclasses point it at their own column
        names, e.g. `{"text": "text"}` for a text classification task or `{"image": "image"}` for an image one. It
        is empty when a task does not declare its columns, which makes those filters raise rather than silently do
        nothing.
        """
        return {}

    def _add_main_score(self, scores: ScoresDict) -> None:
        main_score_name = self.metadata.main_score
        scores["main_score"] = scores[main_score_name]  # ty: ignore[invalid-assignment]
        if self.compute_uncertainty:
            for suffix in ("_std", "_stderr", "_ci_low", "_ci_high"):
                key = f"{main_score_name}{suffix}"
                if key in scores:
                    scores[f"main_score{suffix}"] = scores[key]  # ty: ignore[invalid-assignment]

    def _upload_dataset_to_hub(
        self,
        repo_name: str,
        fields: list[str] | dict[str, str],
        num_proc: int | None = None,
        **kwargs: Any,
    ) -> None:
        if self.dataset is None:
            raise ValueError("Dataset not loaded")

        columns = list(fields)
        configs = self.metadata.eval_langs if self.metadata.is_multilingual else [None]
        for config in configs:
            splits = self.dataset
            message = "Add dataset"
            if config is not None:
                logger.info(f"Converting {config} of {self.metadata.name}")
                splits = self.dataset[config]
                kwargs["config_name"] = config
                message = f"Add {config} dataset"

            upload = DatasetDict()
            for split, data in splits.items():
                if isinstance(data, Dataset):
                    # Selecting columns preserves media features without decoding them.
                    upload[split] = data.select_columns(columns)
                else:
                    upload[split] = Dataset.from_dict(
                        {col: data[col] for col in columns}
                    )
            if isinstance(fields, dict):
                upload = upload.rename_columns(fields)
            upload.push_to_hub(
                repo_name, commit_message=message, num_proc=num_proc, **kwargs
            )

    def _push_dataset_to_hub(
        self,
        repo_name: str,
        num_proc: int | None = None,
    ) -> None:
        raise NotImplementedError

    def push_dataset_to_hub(
        self,
        repo_name: str,
        num_proc: int | None = None,
        *,
        push_eval: bool = False,
        **kwargs: Any,
    ) -> None:
        """Push the dataset to the HuggingFace Hub.

        Args:
            repo_name: The name of the repository to push the dataset to.
            num_proc: Number of processes to use for loading the dataset.
            push_eval: Whether to also push the eval.yaml file to the Hub
            kwargs: Additional keyword arguments passed to the [push_to_hub](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.DatasetDict.push_to_hub).
                This can include things like `private=True` to make the dataset private.

        Examples:
            >>> import mteb
            >>> task = mteb.get_task("Caltech101")
            >>> repo_name = f"myorg/{task.metadata.name}"
            >>> # Push the dataset to the Hub
            >>> task.push_dataset_to_hub(repo_name)
        """
        if not self.data_loaded:
            self.load_data()

        self._push_dataset_to_hub(repo_name, num_proc, **kwargs)
        # dataset repo not creating when pushing card
        self.metadata.push_dataset_card_to_hub(repo_name)
        if push_eval:
            self.push_eval_to_hub()

    def push_eval_to_hub(
        self,
        *,
        create_pr: bool = False,
    ) -> None:
        """Push `eval.yaml` to the HuggingFace Hub

        Args:
            create_pr: Whether to create the PR
        """
        eval_file_name = "eval.yaml"

        existing_eval_path = _get_file_on_hub(
            repo_id=self.metadata.dataset["path"],
            file_name=eval_file_name,
            repo_type="dataset",
        )

        # handle multiple tasks in one repo (e.g. MIRACLRetrievalHardNegatives, MIRACLRetrievalHardNegativesV2)
        existing_eval = None
        if existing_eval_path is not None:
            with Path(existing_eval_path).open(encoding="utf-8") as f:
                existing_eval_dict = yaml.safe_load(f)
            if existing_eval_dict is not None:
                existing_eval = HFEvalMeta.model_validate(existing_eval_dict)

        task_config = self._create_task_hf_config(existing_eval)

        huggingface_hub.upload_file(
            path_or_fileobj=task_config.to_yaml().encode("utf-8"),
            path_in_repo=eval_file_name,
            repo_id=self.metadata.dataset["path"],
            repo_type="dataset",
            commit_message="Add eval config",
            create_pr=create_pr,
        )

    def _create_task_hf_config(
        self, existing_eval: HFEvalMeta | None = None
    ) -> HFEvalMeta:
        eval_task_config = [
            # scores across all subsets and splits
            HFEvalTaskConfig(
                id=self.metadata.name,
                split=None,
                config=None,
            )
        ]

        for subset in self.metadata.hf_subsets:
            for split in self.metadata.eval_splits:
                eval_task_config.append(
                    HFEvalTaskConfig(
                        id=f"{self.metadata.name}_{subset}_{split}",
                        config=subset,
                        split=split,
                    )
                )

        task_config = HFEvalMeta(
            name=self.metadata.name,
            description=self.metadata.description,
            tasks=eval_task_config,
        )
        if existing_eval is not None:
            task_config = task_config.merge(existing_eval)
        return task_config

    @property
    def is_aggregate(self) -> bool:
        """Whether the task is an aggregate of multiple tasks."""
        return False

    @property
    def eval_splits(self) -> Sequence[str]:
        """The evaluation splits of the task."""
        if self._eval_splits:
            return self._eval_splits
        return self.metadata.eval_splits

    @property
    def modalities(self) -> list[Modalities]:
        """The modalities of the task."""
        return self.metadata.modalities

    def __repr__(self) -> str:
        # Format the representation of the task such that it appears as:
        # TaskObjectName(name='{name}', languages={lang1, lang2, ...})

        langs = self.languages
        if len(langs) > 3:
            langs = langs[:3]
            langs.append("...")
        return (
            f"{self.__class__.__name__}(name='{self.metadata.name}', languages={langs})"
        )

    def __hash__(self) -> int:
        return hash(self.metadata)

    def unload_data(self) -> None:
        """Unloads the dataset from memory"""
        if self.data_loaded:
            self.dataset = None
            self.data_loaded = False
            # a task whose data was filtered carries metadata of its own describing that data; unloading it
            # leaves only the published data to reload, so restore the published metadata alongside
            self.__dict__.pop("metadata", None)
            logger.info(f"Unloaded dataset {self.metadata.name} from memory.")
        else:
            msg = f"Dataset `{self.metadata.name}` is not loaded, cannot unload it."
            logger.warning(msg)

    @property
    def superseded_by(self) -> str | None:
        """If the dataset is superseded by another dataset, return the name of the new dataset."""
        return self.metadata.superseded_by


def get_abstask_prompt(task_name: str) -> str:
    """Get the prompt defined by the abstask class (`AbsTask.abstask_prompt`) of a task.

    The task is resolved from the imported task classes instead of the task registry, such that it
    doesn't only work for tasks within mteb, but also for tasks outside of it, e.g. mock tasks or
    user defined tasks.

    Args:
        task_name: The name of the task, e.g. "SciFact".

    Returns:
        The prompt defined by the abstask class of the task, or an empty string if its abstask class
            doesn't define one.
    """
    if task_name not in _task_name_to_prompt:
        prompt = ""
        for task_cls in _iter_task_subclasses():
            # `abstask_prompt` is defined on the abstask class, e.g. `AbsTaskRetrieval`, and is only
            # annotated on `AbsTask`, so abstasks such as `AbsTaskAggregate` don't define one
            if task_cls.metadata.name == task_name:
                prompt = getattr(task_cls, "abstask_prompt", "")
                if prompt:
                    break
        _task_name_to_prompt[task_name] = prompt

    prompt = _task_name_to_prompt[task_name]
    if not prompt:
        log_once.warning(
            f"No prompt found on the abstask class of task '{task_name}'. Using an empty prompt."
        )
    return prompt


def _iter_task_subclasses() -> Iterator[type[AbsTask]]:
    """Iterate over the imported subclasses of `AbsTask` that define a metadata."""
    stack = AbsTask.__subclasses__()
    seen: set[type[AbsTask]] = set()
    while stack:
        subclass = stack.pop()
        if subclass in seen:
            continue
        seen.add(subclass)
        stack.extend(subclass.__subclasses__())
        if getattr(subclass, "metadata", None) is not None:
            yield subclass


_task_name_to_prompt: dict[str, str] = {}

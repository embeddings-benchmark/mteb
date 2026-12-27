from __future__ import annotations

import difflib
import logging
import warnings
from typing import TYPE_CHECKING, Any

from mteb._reject_str import _reject_str
from mteb.languages import LanguageScripts, check_language_code
from mteb.models import (
    ModelMeta,
)
from mteb.models.model_implementations import MODEL_REGISTRY

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from mteb.abstasks import AbsTask
    from mteb.models import MTEBModels
    from mteb.types import Modalities

logger = logging.getLogger(__name__)


def get_model_metas(  # noqa: PLR0913, PLR0917
    model_names: Iterable[str] | None = None,
    languages: Iterable[str] | None = None,
    open_weights: bool | None = None,
    frameworks: Iterable[str] | None = None,
    n_parameters_range: tuple[int | None, int | None] = (None, None),
    use_instructions: bool | None = None,
    zero_shot_on: list[AbsTask] | None = None,
    model_types: Iterable[str] | None = None,
    modalities: Iterable[Modalities] | None = None,
    exclusive_modality_filter: bool = False,
) -> list[ModelMeta]:
    """Load all models' metadata that fit the specified criteria.

    Args:
        model_names: A list of model names to filter by. If None, all models are included.
        languages: A list of languages to filter by, as ISO 639-3 codes (e.g. "eng") or language-script codes (e.g. "eng-Latn").
            Only models supporting all of them are included. If None, all languages are included.
        open_weights: Whether to filter by models with open weights. If None this filter is ignored.
        frameworks: A list of frameworks to filter by. If None, all frameworks are included.
        n_parameters_range: A tuple of lower and upper bounds of the number of parameters to filter by.
            If (None, None), this filter is ignored.
        use_instructions: Whether to filter by models that use instructions. If None, all models are included.
        zero_shot_on: A list of tasks on which the model is zero-shot. If None this filter is ignored.
        model_types: A list of model types to filter by. If None, all model types are included.
        modalities: A list of modalities to filter by. If None, all modalities are included.
        exclusive_modality_filter: If True, only return models whose modalities exactly match the provided
            modalities. If False, return models whose modalities include the provided modalities.

    Returns:
        A list of model metadata objects that fit the specified criteria.

    Raises:
        TypeError: If a list filter is a single string.
    """
    _reject_str(
        model_names=model_names,
        languages=languages,
        frameworks=frameworks,
        model_types=model_types,
        modalities=modalities,
    )
    res = []
    if languages is not None:
        languages = set(languages)
        for lang in languages:
            check_language_code(lang)
    frameworks = set(frameworks) if frameworks is not None else None
    model_types_set = set(model_types) if model_types is not None else None
    modalities_set = set(modalities) if modalities is not None else None

    model_metas: Iterable[ModelMeta] = MODEL_REGISTRY.values()
    if model_names is not None:
        model_metas = dict.fromkeys(get_model_meta(name) for name in model_names)

    for model_meta in model_metas:
        if languages is not None:
            if model_meta.languages is None:
                continue
            supported = LanguageScripts.from_languages_and_scripts(model_meta.languages)
            if not languages.issubset(supported.languages | supported.language_scripts):
                continue
        if (open_weights is not None) and (model_meta.open_weights != open_weights):
            continue
        if (frameworks is not None) and not (frameworks <= set(model_meta.framework)):
            continue
        if (use_instructions is not None) and (
            model_meta.use_instructions != use_instructions
        ):
            continue
        if model_types_set is not None and not model_types_set.intersection(
            model_meta.model_type
        ):
            continue
        if modalities_set is not None:
            model_modalities = set(model_meta.modalities)
            if exclusive_modality_filter:
                if model_modalities != modalities_set:
                    continue
            elif not modalities_set <= model_modalities:
                continue

        lower, upper = n_parameters_range
        n_parameters = model_meta.n_parameters

        if lower is not None or upper is not None:
            if n_parameters is None:
                continue
            if upper is not None and n_parameters > upper:
                continue
            if lower is not None and n_parameters < lower:
                continue

        if zero_shot_on is not None and not model_meta.is_zero_shot_on(zero_shot_on):
            continue
        res.append(model_meta)
    return res


def get_model(
    model_name: str,
    revision: str | None = None,
    device: str | None = None,
    *,
    embed_dim: int | None = None,
    **kwargs: Any,
) -> MTEBModels:
    """A function to fetch and load model object by name.

    !!! note
        This function loads the model into memory. If you only want to fetch the metadata, use [`get_model_meta`](#mteb.get_model_meta) instead.

    Args:
        model_name: Name of the model to fetch
        revision: Revision of the model to fetch
        device: Device used to load the model
        embed_dim: Optional embedding dimension to load the model with. This is only used for models that support loading with a specified embedding dimension, and will be ignored for other models.
        **kwargs: Additional keyword arguments to pass to the model loader

    Returns:
        A model object
    """
    meta = get_model_meta(model_name, revision, fetch_from_hf=True)
    model = meta.load_model(device=device, embed_dim=embed_dim, **kwargs)
    return model


_MODEL_RENAMES: dict[str, str] = {
    "bm25s": "mteb/baseline-bm25s",
    # to store model's eval results to display on benchmark
    "baseline/bm25s": "mteb/baseline-bm25s",
    "baseline/random-cross-encoder-baseline": "mteb/baseline-random-cross-encoder",
    "baseline/random-encoder": "mteb/baseline-random-encoder",
    "baseline/bb25": "mteb/baseline-bb25",
    # Voyage AI is now part of MongoDB; models were moved to the mongodb/ namespace
    "voyageai/voyage-2": "mongodb/voyage-2",
    "voyageai/voyage-3": "mongodb/voyage-3",
    "voyageai/voyage-3-large": "mongodb/voyage-3-large",
    "voyageai/voyage-3-lite": "mongodb/voyage-3-lite",
    "voyageai/voyage-3-m-exp": "mongodb/voyage-3-m-exp",
    "voyageai/voyage-3.5": "mongodb/voyage-3.5",
    "voyageai/voyage-3.5 (output_dtype=binary)": "mongodb/voyage-3.5 (output_dtype=binary)",
    "voyageai/voyage-3.5 (output_dtype=int8)": "mongodb/voyage-3.5 (output_dtype=int8)",
    "voyageai/voyage-4": "mongodb/voyage-4",
    "voyageai/voyage-4-large": "mongodb/voyage-4-large",
    "voyageai/voyage-4-large (embed_dim=2048)": "mongodb/voyage-4-large (embed_dim=2048)",
    "voyageai/voyage-4-large (embed_dim=2048, evolved_prompts=True)": "mongodb/voyage-4-large (embed_dim=2048, evolved_prompts=True)",
    "voyageai/voyage-4-lite": "mongodb/voyage-4-lite",
    "voyageai/voyage-4-nano": "mongodb/voyage-4-nano",
    "voyageai/voyage-code-2": "mongodb/voyage-code-2",
    "voyageai/voyage-code-3": "mongodb/voyage-code-3",
    "voyageai/voyage-finance-2": "mongodb/voyage-finance-2",
    "voyageai/voyage-large-2": "mongodb/voyage-large-2",
    "voyageai/voyage-large-2-instruct": "mongodb/voyage-large-2-instruct",
    "voyageai/voyage-law-2": "mongodb/voyage-law-2",
    "voyageai/voyage-multilingual-2": "mongodb/voyage-multilingual-2",
    "voyageai/voyage-multimodal-3": "mongodb/voyage-multimodal-3",
    # the BLIP-2 models load the image-text matching checkpoints, not the OPT models
    "Salesforce/blip2-opt-2.7b": "Salesforce/blip2-itm-vit-g",
    "Salesforce/blip2-opt-6.7b-coco": "Salesforce/blip2-itm-vit-g-coco",
}


def get_model_meta(
    model_name: str,
    revision: str | None = None,
    fetch_from_hf: bool = False,
    fill_missing: bool = False,
    experiment_kwargs: Mapping[str, Any] | None = None,
) -> ModelMeta:
    """A function to fetch a model metadata object by name.

    Args:
        model_name: Name of the model to fetch
        revision: Revision of the model to fetch
        fetch_from_hf: Whether to fetch the model from HuggingFace Hub if not found in the registry
        fill_missing: Fill missing attributes from the metadata including number of parameters and memory usage.
        experiment_kwargs: Optional dictionary of parameters to fill in the metadata for experimental models.

    Returns:
        A model metadata object
    """
    if model_name in _MODEL_RENAMES:
        new_name = _MODEL_RENAMES[model_name]
        msg = f"The model '{model_name}' has been renamed to '{new_name}'. To prevent this warning use the new name."
        warnings.warn(msg, DeprecationWarning, stacklevel=2)
        model_name = new_name

    if model_name in MODEL_REGISTRY:
        model_meta = MODEL_REGISTRY[model_name]

        if revision and (not model_meta.revision == revision):
            raise ValueError(
                f"Model revision {revision} not found for model {model_name}. Expected {model_meta.revision}."
            )

        if experiment_kwargs is not None:
            model_meta = model_meta.model_copy(
                update={"experiment_kwargs": experiment_kwargs}
            )

        if fill_missing and fetch_from_hf:
            original_meta_dict = model_meta.model_dump()
            new_meta = ModelMeta.from_hub(model_name, fill_missing=fill_missing)
            new_meta_dict = new_meta.model_dump(exclude_none=True)

            updates = {
                k: v
                for k, v in new_meta_dict.items()
                if original_meta_dict.get(k) is None
            }

            if updates:
                return model_meta.model_copy(update=updates)
        return model_meta

    if fetch_from_hf:
        logger.info(
            f"Model not found in model registry. Attempting to extract metadata by loading the model ({model_name}) using HuggingFace."
        )
        meta = ModelMeta.from_hub(model_name, revision)
        if experiment_kwargs is not None:
            meta = meta.model_copy(update={"experiment_kwargs": experiment_kwargs})
        return meta

    not_found_msg = f"Model '{model_name}' not found in MTEB registry"
    not_found_msg += " nor on the Huggingface Hub." if fetch_from_hf else "."

    close_matches = difflib.get_close_matches(model_name, MODEL_REGISTRY.keys())
    exact_no_org_matches = [
        mdl for mdl in MODEL_REGISTRY if mdl.split("/")[-1] == model_name
    ]
    if exact_no_org_matches:
        close_matches = list(dict.fromkeys([*exact_no_org_matches, *close_matches]))

    suggestion = ""
    if close_matches:
        if len(close_matches) > 1:
            suggestion = f" Did you mean: '{close_matches[0]}' or {close_matches[1]}?"
        else:
            suggestion = f" Did you mean: '{close_matches[0]}'?"

    raise KeyError(not_found_msg + suggestion)

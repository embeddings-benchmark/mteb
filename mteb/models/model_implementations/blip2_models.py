from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models.models_protocols import EncoderProtocol
    from mteb.types import Array, BatchedInput, PromptType

BLIP2_CITATION = """@inproceedings{li_blip-2_2023,
    author = {Li, Junnan and Li, Dongxu and Savarese, Silvio and Hoi, Steven},
    title = {BLIP-2: bootstrapping language-image pre-training with frozen image encoders and large language models},
    year = {2023},
    publisher = {JMLR.org},
    booktitle = {Proceedings of the 40th International Conference on Machine Learning},
    articleno = {814},
    numpages = {13},
    location = {Honolulu, Hawaii, USA},
    series = {ICML'23}
}"""


def blip2_loader(model_name: str, **kwargs: Any) -> EncoderProtocol:
    import torch

    class BLIP2Model(AbsEncoder):
        def __init__(
            self,
            model_name: str,
            revision: str,
            itm_model_name: str,
            itm_revision: str,
            device: str | None = None,
            **kwargs: Any,
        ):
            import torch

            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"

            from transformers import Blip2ForImageTextRetrieval, Blip2Processor

            self.model_name = model_name
            self.device = device
            # LAVIS's Blip2ITM loaded the BLIP-2 image-text matching checkpoints, not the OPT models.
            # itm_model_name is their conversion to transformers.
            self.model = Blip2ForImageTextRetrieval.from_pretrained(
                itm_model_name, revision=itm_revision
            ).to(self.device)
            self.processor = Blip2Processor.from_pretrained(
                itm_model_name, revision=itm_revision
            )

        def get_text_embeddings(
            self,
            texts: DataLoader[BatchedInput],
            show_progress_bar: bool = True,
            **kwargs: Any,
        ) -> Array:
            all_text_embeddings = []

            with torch.no_grad():
                for batch in tqdm(
                    texts, disable=not show_progress_bar, desc="Text Encoding"
                ):
                    text_tokens = self.processor.tokenizer(
                        batch["text"],
                        padding="max_length",
                        truncation=True,
                        # max_txt_len of LAVIS's Blip2ITM:
                        # https://github.com/salesforce/LAVIS/blob/05cb670f47296522e24e7727e366b4a997d28582/lavis/models/blip2_models/blip2_image_text_matching.py#L38
                        max_length=32,
                        return_tensors="pt",
                    ).to(self.device)
                    text_outputs = self.model.qformer(
                        query_embeds=self.model.embeddings(
                            input_ids=text_tokens["input_ids"]
                        ),
                        query_length=0,
                        attention_mask=text_tokens["attention_mask"],
                    ).last_hidden_state[:, 0, :]
                    all_text_embeddings.append(text_outputs.cpu())
            all_text_embeddings = torch.cat(all_text_embeddings, dim=0)
            return all_text_embeddings

        def get_image_embeddings(
            self,
            images: DataLoader[BatchedInput],
            show_progress_bar: bool = True,
            **kwargs: Any,
        ) -> Array:
            all_image_embeddings = []

            with torch.no_grad():
                for batch in tqdm(
                    images, disable=not show_progress_bar, desc="Image Encoding"
                ):
                    inputs = self.processor(
                        images=batch["image"], return_tensors="pt", padding=True
                    )
                    image_states = self.model.vision_model(
                        pixel_values=inputs["pixel_values"].to(self.device)
                    ).last_hidden_state
                    image_outputs = self.model.qformer(
                        query_embeds=self.model.query_tokens.expand(
                            image_states.shape[0], -1, -1
                        ),
                        encoder_hidden_states=image_states,
                    ).last_hidden_state[:, 0, :]
                    all_image_embeddings.append(image_outputs.cpu())

            all_image_embeddings = torch.cat(all_image_embeddings, dim=0)
            return all_image_embeddings

        def get_multimodal_embeddings(
            self,
            inputs: DataLoader[BatchedInput],
            show_progress_bar: bool = True,
            **kwargs: Any,
        ) -> Array:
            all_multimodal_embeddings = []

            with torch.no_grad():
                # check dataloader batch size is the same as batch size
                for batch in tqdm(
                    inputs, disable=not show_progress_bar, desc="Multimodal Encoding"
                ):
                    # LAVIS's extract_features does not truncate the text to max_txt_len:
                    # https://github.com/salesforce/LAVIS/blob/05cb670f47296522e24e7727e366b4a997d28582/lavis/models/blip2_models/blip2_qformer.py#L476
                    model_inputs = self.processor(
                        images=batch["image"],
                        text=batch["text"],
                        return_tensors="pt",
                        padding=True,
                    ).to(self.device)
                    multimodal_outputs = self.model(
                        **model_inputs, use_image_text_matching_head=True
                    ).text_model_output.last_hidden_state[:, 0, :]
                    all_multimodal_embeddings.append(multimodal_outputs.cpu())

            return torch.cat(all_multimodal_embeddings, dim=0)

        def encode(
            self,
            inputs: DataLoader[BatchedInput],
            *,
            task_metadata: TaskMetadata,
            hf_split: str,
            hf_subset: str,
            prompt_type: PromptType | None = None,
            **kwargs: Any,
        ) -> Array:
            # TODO: find out if BLIP has a prescribed way of fusing text and image embeddings
            text_embeddings = None
            image_embeddings = None

            if "text" in inputs.dataset.features and "image" in inputs.dataset.features:
                return self.get_multimodal_embeddings(inputs)

            if "text" in inputs.dataset.features:
                text_embeddings = self.get_text_embeddings(inputs, **kwargs)
            if "image" in inputs.dataset.features:
                image_embeddings = self.get_image_embeddings(inputs, **kwargs)

            if text_embeddings is not None and image_embeddings is not None:
                if len(text_embeddings) != len(image_embeddings):
                    raise ValueError(
                        "The number of texts and images must have the same length"
                    )
                fused_embeddings = text_embeddings + image_embeddings
                return fused_embeddings
            if text_embeddings is not None:
                return text_embeddings
            if image_embeddings is not None:
                return image_embeddings
            raise ValueError

    return BLIP2Model(model_name, **kwargs)


blip2_training_datasets = set(
    # COCO
    # CC3M+CC12M+SBU
    # LAION400M
)

blip2_opt_2_7b = ModelMeta(
    loader=blip2_loader,
    loader_kwargs={
        "itm_model_name": "Salesforce/blip2-itm-vit-g",
        "itm_revision": "520bf73fd0ef6ccce791cd3f06908040aef2d8cc",
    },
    name="Salesforce/blip2-opt-2.7b",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="51572668da0eb669e01a189dc22abe6088589a24",
    release_date="2024-03-22",
    modalities=["image", "text"],
    n_parameters=3_740_000_000,
    n_embedding_parameters=128696320,
    memory_usage_mb=14285,
    max_tokens=None,
    embed_dim=768,
    license="mit",
    open_weights=True,
    public_training_code="https://github.com/salesforce/LAVIS/tree/main/projects/blip2",
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/Salesforce/blip2-opt-2.7b",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=blip2_training_datasets,
    citation=BLIP2_CITATION,
    extra_requirements_groups=["transformers>=4.45.0"],
)

blip2_opt_6_7b_coco = ModelMeta(
    loader=blip2_loader,
    loader_kwargs={
        "itm_model_name": "Salesforce/blip2-itm-vit-g-coco",
        "itm_revision": "6e024f1ed9fa106f4611d7922d270eaccac6cd7e",
    },
    name="Salesforce/blip2-opt-6.7b-coco",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="0d580de59320a25a4d2c386387bcef310d5f286e",
    release_date="2024-03-31",
    modalities=["image", "text"],
    n_parameters=7_750_000_000,
    n_embedding_parameters=205914112,
    memory_usage_mb=29577,
    max_tokens=None,
    embed_dim=768,
    license="mit",
    open_weights=True,
    public_training_code="https://github.com/salesforce/LAVIS/tree/main/projects/blip2",
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/Salesforce/blip2-opt-6.7b-coco",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=blip2_training_datasets,
    citation=BLIP2_CITATION,
    extra_requirements_groups=["transformers>=4.45.0"],
)

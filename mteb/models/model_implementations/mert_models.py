from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models import ModelMeta
from mteb.models.model_implementations.wav2vec2_models import Wav2Vec2AudioWrapper

if TYPE_CHECKING:
    import torch
    from transformers import BatchFeature


class MERTWrapper(Wav2Vec2AudioWrapper):
    """Audio-only MERT music encoders (v1 and v2), mean pooled over time.

    Reuses the wav2vec2 batching and pooling; only model loading and the
    hidden state readout differ. v1 is a HuBERT-style model with a group-norm
    conv feature encoder, so clips are encoded one at a time (padding changes
    the embeddings). v2 encodes each distinct length separately inside its
    forward pass and returns a frame mask, so batching does not change the
    embeddings.
    """

    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        max_audio_length_seconds: float | None = None,
        hidden_layer: int = -1,
        **kwargs: Any,
    ):
        import torch
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_name = model_name
        self.device = device
        self.max_audio_length_seconds = max_audio_length_seconds
        # -1 (default) mean pools last_hidden_state; any other value indexes
        # the outputs of the transformer blocks (0 is the first block)
        self.hidden_layer = hidden_layer

        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            model_name, revision=revision
        )
        self.model = AutoModel.from_pretrained(
            model_name, revision=revision, trust_remote_code=True
        ).to(self.device)
        self.model.eval()
        self.sampling_rate = self.feature_extractor.sampling_rate  # 24 kHz
        self.is_v2 = self.model.config.model_type == "mert2"
        if self.is_v2:
            # https://huggingface.co/m-a-p/MERT-v2-30s/blob/main/config.json
            self.min_samples = self.model.config.minimum_input_samples
            self.per_clip = False
        else:
            # receptive field of the conv feature encoder (class default, 400)
            self.per_clip = self.model.config.feat_extract_norm != "layer"
            # the v1 remote code overrides HubertModel.forward, which skips the
            # hidden state capture of transformers 5, so record block outputs
            self._block_outputs: list[torch.Tensor] = []
            if hidden_layer != -1:
                for layer in self.model.encoder.layers:
                    layer.register_forward_hook(self._record_block)

    def _record_block(
        self,
        module: torch.nn.Module,
        args: tuple[torch.Tensor, ...],
        output: torch.Tensor | tuple[torch.Tensor, ...],
    ) -> None:
        self._block_outputs.append(output[0] if isinstance(output, tuple) else output)

    def _hidden_states_and_mask(
        self, feature_inputs: BatchFeature
    ) -> tuple[torch.Tensor, torch.Tensor]:
        use_last = self.hidden_layer == -1
        if not self.is_v2:
            self._block_outputs.clear()
        outputs = self.model(
            feature_inputs.input_values,
            attention_mask=feature_inputs.attention_mask,
            output_hidden_states=self.is_v2 and not use_last,
        )
        if use_last:
            hidden = outputs.last_hidden_state
        elif self.is_v2:
            hidden = outputs.hidden_states[self.hidden_layer]
        else:
            hidden = self._block_outputs[self.hidden_layer]
        if self.is_v2:
            mask = outputs.feature_attention_mask
        else:
            mask = self.model._get_feature_vector_attention_mask(
                hidden.shape[1], feature_inputs.attention_mask
            )
        return hidden, mask.to(hidden.dtype)


MERT_V1_CITATION = r"""
@inproceedings{li_mert_2024,
  author = {Li, Yizhi and Yuan, Ruibin and Zhang, Ge and Ma, Yinghao and Chen, Xingran and Yin, Hanzhi and Xiao, Chenghao and Lin, Chenghua and Ragni, Anton and Benetos, Emmanouil and Gyenge, Norbert and Dannenberg, Roger and Liu, Ruibo and Chen, Wenhu and Xia, Gus and Shi, Yemin and Huang, Wenhao and Wang, Zili and Guo, Yike and Fu, Jie},
  booktitle = {International Conference on Learning Representations},
  eprint = {2306.00107},
  title = {{MERT}: Acoustic Music Understanding Model with Large-Scale Self-supervised Training},
  url = {https://arxiv.org/abs/2306.00107},
  year = {2024},
}
"""

MERT_V2_CITATION = r"""
@article{yuan_yue2_2026,
  author = {Yuan, Ruibin and Pan, Jiahao and Jiang, Junyan and Wu, Zhiyue and Zhou, Ziya and Sun, Jiankai and Li, Yizhi and Zhang, Ge and Gu, Yicheng and Tian, Zeyue and Dai, Junyu and Lin, Hanfeng and Li, Kai and Wu, Shangda and Liu, Xuanjie and Wang, Jiaming and Liu, Zihan and Wang, Yue and Ma, Yinghao and Yin, Hanzhi and Chen, Kangrui and Zhang, Xinyue and Ma, Ziyang and Liao, Mengqi and Zhao, Hejia and Huang, Guowei and Yan, Chao and Ke, Lei and Yu, Jianwei and Liu, Bei and Guo, Joe and Xue, Liumeng and Xia, Gus and Xue, Wei and Guo, Yike},
  eprint = {2609.33757},
  journal = {arXiv preprint arXiv:2609.33757},
  title = {{YuE2}: Unifying Symbolic and Audio Music Generation at Frontier Quality},
  url = {https://arxiv.org/abs/2609.33757},
  year = {2026},
}
"""

_MERT_COMMON = dict(
    loader=MERTWrapper,
    languages=None,
    open_weights=True,
    max_tokens=None,
    n_embedding_parameters=0,
    license="cc-by-nc-4.0",
    similarity_fn_name="cosine",
    framework=["PyTorch", "Transformers"],
    use_instructions=False,
    # self-supervised pretraining on in-house music collections, no mteb datasets
    training_datasets=set(),
    modalities=["audio"],
)

mert_v1_95m = ModelMeta(
    name="m-a-p/MERT-v1-95M",
    revision="12af15fef9d0ac838c3f475bfbbf26d2060dd4f5",
    release_date="2023-03-17",
    # uncapped: conv positional embedding, pretrained on 5 s excerpts
    # https://huggingface.co/m-a-p/MERT-v1-95M/blob/main/config.json
    loader_kwargs=dict(max_audio_length_seconds=None),
    n_parameters=94_371_712,
    memory_usage_mb=360,
    embed_dim=768,
    reference="https://huggingface.co/m-a-p/MERT-v1-95M",
    public_training_code="https://github.com/yizhilll/MERT",
    public_training_data=None,
    citation=MERT_V1_CITATION,
    **_MERT_COMMON,
)

mert_v1_330m = ModelMeta(
    name="m-a-p/MERT-v1-330M",
    revision="5240c2708a5acaee1007f43fb9735c7dcd0b78c9",
    release_date="2023-03-17",
    loader_kwargs=dict(max_audio_length_seconds=None),
    n_parameters=315_428_992,
    memory_usage_mb=1203,
    embed_dim=1024,
    reference="https://huggingface.co/m-a-p/MERT-v1-330M",
    public_training_code="https://github.com/yizhilll/MERT",
    public_training_data=None,
    citation=MERT_V1_CITATION,
    **_MERT_COMMON,
)

mert_v2_30s = ModelMeta(
    name="m-a-p/MERT-v2-30s",
    # 2026-12-08 fix: earlier revisions load the rotary frequencies as
    # uninitialised memory under transformers 5 (NaN or wrong features)
    revision="10fb6d4cfd07074c05a507628153e11810bc9b0d",
    release_date="2026-09-09",
    # pretrained on 30 s excerpts; the model card encodes the first 30 s
    # https://huggingface.co/m-a-p/MERT-v2-30s/blob/main/config.json (context_seconds)
    loader_kwargs=dict(max_audio_length_seconds=30.0),
    n_parameters=632_295_808,
    memory_usage_mb=2412,
    embed_dim=1024,
    reference="https://huggingface.co/m-a-p/MERT-v2-30s",
    public_training_code=None,
    public_training_data=None,
    citation=MERT_V2_CITATION,
    **_MERT_COMMON,
)

mert_v2_fullsong = ModelMeta(
    name="m-a-p/MERT-v2-FullSong",
    revision="ef3b0e441d17b9f6ecd3b031d8d6d2d8f25fc683",
    release_date="2026-09-09",
    # continued pretraining on full songs up to 360 s
    # https://huggingface.co/m-a-p/MERT-v2-FullSong/blob/main/config.json (context_seconds)
    loader_kwargs=dict(max_audio_length_seconds=360.0),
    n_parameters=632_295_808,
    memory_usage_mb=2412,
    embed_dim=1024,
    reference="https://huggingface.co/m-a-p/MERT-v2-FullSong",
    public_training_code=None,
    public_training_data=None,
    adapted_from="m-a-p/MERT-v2-30s",
    citation=MERT_V2_CITATION,
    **_MERT_COMMON,
)

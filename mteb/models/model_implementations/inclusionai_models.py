from mteb.models.model_meta import ModelMeta
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

SKILL_VENUS_CITATION = """@article{team_skill-venus_2026,
  author = {Venus Team and Dai, Sunhao and Qu, Changle and Tang, Minghao and Wu, Xiaofeng and Chen, Jingwen and Ni, Shiyu and Tong, Qiao and Wang, Guoqing and Zhang, Changshuo and Bi, Keping and Meng, Changhua and Wang, Weiqiang},
  journal = {arXiv preprint arXiv:2611.38132},
  title = {Skill-Venus: Towards Agent-Oriented Skill Search},
  year = {2026},
}"""

skill_venus_embedding_0_6b = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="inclusionAI/Skill-Venus-Embedding-0.6B",
    model_type=["dense"],
    languages=None,
    open_weights=True,
    revision="33d060aee1b6f08623f4b65586d3aa74aabab74a",
    release_date="2026-11-26",
    n_parameters=595_776_512,
    n_embedding_parameters=155_309_056,
    memory_usage_mb=2273,
    embed_dim=1024,
    max_tokens=8192,
    license="apache-2.0",
    reference="https://huggingface.co/inclusionAI/Skill-Venus-Embedding-0.6B",
    similarity_fn_name="cosine",
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    public_training_code="https://github.com/inclusionAI/Skill-Venus",
    public_training_data="https://huggingface.co/datasets/inclusionAI/Skill-Venus-Data",
    training_datasets={"SkillRetRetrieval"},
    adapted_from="Qwen/Qwen3-Embedding-0.6B",
    extra_requirements_groups=["transformers-v5"],
    citation=SKILL_VENUS_CITATION,
)

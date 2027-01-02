from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

CITATION = r"""
@inproceedings{jiang_avmeme_2026,
  author = {Jiang, Xilin and Wang, Qiaolin and Wu, Junkai and He, Xiaomin and Xu, Zhongweiyang and Ma, Yinghao and Piao, Minshuo and Yang, Kaiyi and Zheng, Xiuwen and Shimizu, Riki and Chen, Yicong and Firoozi, Arsalan and Mischler, Gavin and Dindar, Sukru S and Antonello, Richard and He, Linyang and Hsieh, Tsun-An and Fan, Xulin and Wu, Yulun and Ma, Yuesheng and Amballa, Chaitanya and Chen, Weixiong and Hai, Jiarui and Li, Ruisi and Choudhari, Vishal and Han, Cong and Li, Yinghao A and Flinker, Adeen and Elhilali, Mounya and Benetos, Emmanouil and Hasegawa-Johnson, Mark and Roy Choudhury, Romit and Mesgarani, Nima},
  booktitle = {Third Annual Conference on Language Modeling (COLM 2026)},
  collection = {COLM 2026},
  doi = {10.52202/087202-0544},
  pages = {16420–16443},
  publisher = {COLM (Conference on Language Modeling)},
  series = {COLM 2026},
  title = {AVMeme Exam: A Multimodal Multilingual Multicultural Benchmark for LLMs’ Contextual and Cultural Knowledge and Thinking},
  url = {https://doi.org/10.52202/087202-0544},
  year = {2026},
}
"""


class AVMemeAudioVideoZeroShotClassification(AbsTaskRetrieval):
    query_prompt_type = None
    document_prompt_type = None

    metadata = TaskMetadata(
        name="AVMemeAudioVideoZeroShot",
        description="AVMeme Exam is a multimodal, multilingual, and multicultural benchmark of over 1,000 iconic Internet audio-visual memes spanning speech, songs, music, and sound effects. Each meme is paired with a Q&A assessing levels of understanding from surface content to context, emotion, usage, and world knowledge. This zero-shot classification task predicts the sound category of each meme clip.",
        reference="https://doi.org/10.52202/087202-0544",
        dataset={
            "path": "mteb/AVMemeAudioVideoZeroShot",
            "revision": "b5e76b9f1a358521e6d99eb9c34ed58fb4da9c12",
        },
        type="VideoZeroshotClassification",
        category="va2t",
        eval_splits=["test"],
        eval_langs=[
            "bos-Latn",
            "bre-Latn",
            "deu-Latn",
            "eng-Latn",
            "fas-Arab",
            "fin-Latn",
            "fra-Latn",
            "hin-Deva",
            "ita-Latn",
            "jpn-Jpan",
            "kor-Hang",
            "por-Latn",
            "rus-Cyrl",
            "spa-Latn",
            "tel-Telu",
            "zho-Hans",
        ],
        main_score="accuracy",
        date=("2026-01-25", "2026-01-25"),
        domains=["Entertainment", "Social", "Web"],
        task_subtypes=["Topic classification"],
        license="https://huggingface.co/datasets/naplab/AVMeme-Exam#license",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["video", "audio", "text"],
        sample_creation="found",
        bibtex_citation=CITATION,
        is_beta=True,
    )


class AVMemeVideoZeroShotClassification(AbsTaskRetrieval):
    query_prompt_type = None
    document_prompt_type = None

    metadata = TaskMetadata(
        name="AVMemeVideoZeroShot",
        description="AVMeme Exam is a multimodal, multilingual, and multicultural benchmark of over 1,000 iconic Internet audio-visual memes spanning speech, songs, music, and sound effects. Each meme is paired with a Q&A assessing levels of understanding from surface content to context, emotion, usage, and world knowledge. This zero-shot classification task predicts the sound category of each meme clip.",
        reference="https://doi.org/10.52202/087202-0544",
        dataset={
            "path": "mteb/AVMemeVideoZeroShot",
            "revision": "7c4c98c10779d155126fee259acfd85dbd11318a",
        },
        type="VideoZeroshotClassification",
        category="v2t",
        eval_splits=["test"],
        eval_langs=[
            "bos-Latn",
            "bre-Latn",
            "deu-Latn",
            "eng-Latn",
            "fas-Arab",
            "fin-Latn",
            "fra-Latn",
            "hin-Deva",
            "ita-Latn",
            "jpn-Jpan",
            "kor-Hang",
            "por-Latn",
            "rus-Cyrl",
            "spa-Latn",
            "tel-Telu",
            "zho-Hans",
        ],
        main_score="accuracy",
        date=("2026-01-25", "2026-01-25"),
        domains=["Entertainment", "Social", "Web"],
        task_subtypes=["Topic classification"],
        license="https://huggingface.co/datasets/naplab/AVMeme-Exam#license",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["video", "text"],
        sample_creation="found",
        bibtex_citation=CITATION,
        is_beta=True,
    )

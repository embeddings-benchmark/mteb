from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class AVMemeAudioVideoClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="AVMemeAudioVideoClassification",
        description="AVMeme Exam is a multimodal, multilingual, and multicultural benchmark of over 1,000 iconic Internet audio-visual memes spanning speech, songs, music, and sound effects. Each meme is paired with a Q&A assessing levels of understanding from surface content to context, emotion, usage, and world knowledge. This classification task predicts the sound category of each meme clip.",
        reference="https://doi.org/10.52202/087202-0544",
        dataset={
            "path": "mteb/AVMeme-Exam",
            "revision": "7070d1979d9a4943dd49b2e72858eb1e54f6bd5b",
        },
        type="VideoClassification",
        category="va2c",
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
        modalities=["video", "audio"],
        sample_creation="found",
        bibtex_citation=r"""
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
""",
    )
    input_column_name = ("video", "audio")
    label_column_name: str = "category"
    is_cross_validation: bool = True
    train_split: str = "test"


class AVMemeVideoClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="AVMemeVideoClassification",
        description="AVMeme Exam is a multimodal, multilingual, and multicultural benchmark of over 1,000 iconic Internet audio-visual memes spanning speech, songs, music, and sound effects. Each meme is paired with a Q&A assessing levels of understanding from surface content to context, emotion, usage, and world knowledge. This classification task predicts the sound category of each meme clip.",
        reference="https://doi.org/10.52202/087202-0544",
        dataset={
            "path": "mteb/AVMeme-Exam",
            "revision": "7070d1979d9a4943dd49b2e72858eb1e54f6bd5b",
        },
        type="VideoClassification",
        category="v2c",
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
        modalities=["video"],
        sample_creation="found",
        bibtex_citation=r"""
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
""",
    )
    input_column_name = "video"
    label_column_name: str = "category"
    is_cross_validation: bool = True
    train_split: str = "test"

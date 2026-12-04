from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class MMARAT2TReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="MMARAT2TReranking",
        description=(
            "MMAR audio+text-to-text multiple-choice question answering. Given "
            "a real-world audio clip (speech, sound, music, or a mix) and a "
            "written question that needs multi-step reasoning over the audio, "
            "rank the original text answer options. Uses all 1,000 source "
            "items with the answer corrections published by the authors, each "
            "with two to six options and one correct answer."
        ),
        reference="https://arxiv.org/abs/2505.13032",
        dataset={
            "path": "omkar334/MMAR-MTEB",
            "revision": "aba358631f437fec3692358caae18acdd6bfb780",
        },
        type="Any2AnyReranking",
        category="at2t",
        modalities=["audio", "text"],
        eval_splits=["test"],
        eval_langs=[
            "deu-Latn",
            "eng-Latn",
            "fra-Latn",
            "ita-Latn",
            "jpn-Jpan",
            "kor-Hang",
            "rus-Cyrl",
            "spa-Latn",
            "zho-Hans",
        ],
        main_score="accuracy",
        date=("2025-05-19", "2025-05-19"),
        domains=["AudioScene", "Speech", "Music", "Web"],
        task_subtypes=["Question answering"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{ma_mmar_2025,
  author = {Ma, Ziyang and Ma, Yinghao and Zhu, Yanqiao and Yang, Chen and Chao, Yi-Wen and Xu, Ruiyang and Chen, Wenxi and Chen, Yuanzhe and Chen, Zhuo and Cong, Jian and Li, Kai and Li, Keliang and Li, Siyou and Li, Xinfeng and Li, Xiquan and Lian, Zheng and Liang, Yuzhe and Liu, Minghao and Niu, Zhikang and Wang, Tianrui and Wang, Yuping and Wang, Yuxuan and Wu, Yihao and Yang, Guanrou and Yu, Jianwei and Yuan, Ruibin and Zheng, Zhisheng and Zhou, Ziya and Zhu, Haina and Xue, Wei and Benetos, Emmanouil and Yu, Kai and Chng, Eng-Siong and Chen, Xie},
  booktitle = {Advances in Neural Information Processing Systems 38},
  doi = {10.52202/085713-2252},
  title = {MMAR: A Challenging Benchmark for Deep Reasoning in Speech, Audio, Music, and Their Mix},
  year = {2025},
}
""",
        is_public=True,
    )

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class SciMMIR(AbsTaskRetrieval):
    query_prompt_type = None
    document_prompt_type = None

    metadata = TaskMetadata(
        name="SciMMIR",
        description="SciMMIR.",
        reference="https://huggingface.co/datasets/m-a-p/SciMMIR",
        dataset={
            "path": "mteb/SciMMIRZeroShot",
            "revision": "e9c95e975d4472a449a506bcb0e017e03cd219f9",
        },
        type="ZeroShotClassification",
        category="i2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2023-05-01", "2023-10-30"),
        domains=["Academic"],
        task_subtypes=["Caption Pairing", "Rendered Texts Understanding"],
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{wu_scimmir_2024,
  address = {Bangkok, Thailand},
  author = {Wu, Siwei and Li, Yizhi and Zhu, Kang and Zhang, Ge and Liang, Yiming and Ma, Kaijing and Xiao, Chenghao and Zhang, Haoran and Yang, Bohao and Chen, Wenhu and Huang, Wenhao and Al Moubayed, Noura and Fu, Jie and Lin, Chenghua},
  booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2024},
  doi = {10.18653/v1/2024.findings-acl.746},
  editor = {Ku, Lun-Wei and Martins, Andre and Srikumar, Vivek},
  month = {aug},
  pages = {12560--12574},
  publisher = {Association for Computational Linguistics},
  title = {{S}ci{MMIR}: Benchmarking Scientific Multi-modal Information Retrieval},
  url = {https://aclanthology.org/2024.findings-acl.746/},
  year = {2024},
}
""",
    )

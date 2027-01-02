from mteb.abstasks.task_metadata import TaskMetadata
from mteb.abstasks.text.bitext_mining import AbsTaskBitextMining

_EVAL_LANGS = {
    "mfe_Latn-eng_Latn": ["mfe-Latn", "eng-Latn"],
    "eng_Latn-mfe_Latn": ["eng-Latn", "mfe-Latn"],
    "mfe_Latn-fra_Latn": ["mfe-Latn", "fra-Latn"],
    "fra_Latn-mfe_Latn": ["fra-Latn", "mfe-Latn"],
}


class MorisienMTBitextMining(AbsTaskBitextMining):
    metadata = TaskMetadata(
        name="MorisienMTBitextMining",
        dataset={
            "path": "mteb/MorisienMTBitextMining",
            "revision": "45f511e86cc511a422a130f2d23a2697e279efa2",
        },
        description=(
            "Human-aligned parallel text test set pairing Mauritian Creole (Kreol Morisien) with English and French, "
            "from the held-out test split of MorisienMT."
        ),
        reference="https://aclanthology.org/2022.findings-aacl.3/",
        type="BitextMining",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=_EVAL_LANGS,
        main_score="f1",
        date=(
            "2010-01-01",
            "2022-06-01",
        ),  # estimated: aggregated from earlier published translations
        domains=["Written", "Religious", "Government", "Fiction"],
        task_subtypes=[],
        license="mit",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@misc{b_morisien-embed_2026,
  author = {B, Singaraj},
  doi = {10.5281/zenodo.21877805},
  publisher = {Zenodo},
  title = {morisien-embed: A Dedicated Text Embedding Model and Benchmark for Mauritian Creole (Kreol Morisien)},
  year = {2026},
}

@inproceedings{dabre_morisienmt_2022,
  address = {Online only},
  author = {Dabre, Raj and Sukhoo, Aneerav},
  booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {AACL}-{IJCNLP} 2022},
  doi = {10.18653/v1/2022.findings-aacl.3},
  editor = {He, Yulan and Ji, Heng and Li, Sujian and Liu, Yang and Chang, Chua-Hui},
  month = {nov},
  pages = {22--29},
  publisher = {Association for Computational Linguistics},
  title = {{K}reol{M}orisien{MT}: A Dataset for Mauritian Creole Machine Translation},
  url = {https://aclanthology.org/2022.findings-aacl.3/},
  year = {2022},
}
""",
    )

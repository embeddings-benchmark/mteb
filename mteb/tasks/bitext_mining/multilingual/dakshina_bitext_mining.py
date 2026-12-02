from mteb.abstasks.task_metadata import TaskMetadata
from mteb.abstasks.text.bitext_mining import AbsTaskBitextMining

# native script -> the same language romanized (Latin script)
_LANGUAGES = {
    "ben_Beng-ben_Latn": ["ben-Beng", "ben-Latn"],
    "guj_Gujr-guj_Latn": ["guj-Gujr", "guj-Latn"],
    "hin_Deva-hin_Latn": ["hin-Deva", "hin-Latn"],
    "kan_Knda-kan_Latn": ["kan-Knda", "kan-Latn"],
    "mal_Mlym-mal_Latn": ["mal-Mlym", "mal-Latn"],
    "mar_Deva-mar_Latn": ["mar-Deva", "mar-Latn"],
    "pan_Guru-pan_Latn": ["pan-Guru", "pan-Latn"],
    "snd_Arab-snd_Latn": ["snd-Arab", "snd-Latn"],
    "sin_Sinh-sin_Latn": ["sin-Sinh", "sin-Latn"],
    "tam_Taml-tam_Latn": ["tam-Taml", "tam-Latn"],
    "tel_Telu-tel_Latn": ["tel-Telu", "tel-Latn"],
    "urd_Arab-urd_Latn": ["urd-Arab", "urd-Latn"],
}


class DakshinaBitextMining(AbsTaskBitextMining):
    metadata = TaskMetadata(
        name="DakshinaBitextMining",
        dataset={
            "path": "cidcodes/dakshina-romanized-bitext",
            "revision": "ef511c89ad475160aabe7c9a9824df8f6bf1d0d9",
        },
        description=(
            "Native-script sentences paired with their romanization (the same sentence typed in the Latin alphabet) in 12 "
            "South Asian languages, from the romanized test split of the Dakshina dataset. The romanizations were written "
            "by native speakers and show the spelling variation of real romanized text."
        ),
        reference="https://github.com/google-research-datasets/dakshina",
        type="BitextMining",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=_LANGUAGES,
        main_score="f1",
        date=("2019-01-01", "2020-05-01"),
        domains=["Encyclopaedic", "Written"],
        task_subtypes=[],
        license="cc-by-sa-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        # Wikipedia sentences, romanized by native speakers for the dataset
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{roark-etal-2020-processing,
  archiveprefix = {arXiv},
  author = {Roark, Brian and Wolf-Sonkin, Lawrence and Kirov, Christo and Mielke, Sabrina J. and Johny, Cibu and Demirsahin, Isin and Hall, Keith},
  booktitle = {Proceedings of the Twelfth Language Resources and Evaluation Conference},
  eprint = {2007.01176},
  pages = {2413--2423},
  publisher = {European Language Resources Association},
  title = {Processing {S}outh {A}sian Languages Written in the {L}atin Script: the {D}akshina Dataset},
  url = {https://aclanthology.org/2020.lrec-1.294/},
  year = {2020},
}
""",
    )

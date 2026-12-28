from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class CSTRVCTKAccentID(AbsTaskClassification):
    metadata = TaskMetadata(
        name="CSTRVCTKAccentID",
        description="Accent classification from CSTR-VCTK dataset. This is a stratified and downsampled version of the original dataset. The dataset was recorded with 2 different microphones, and this mini version uniformly samples data from the 2 microphone types.",
        reference="https://datashare.ed.ac.uk/handle/10283/3443",
        dataset={
            "path": "mteb/cstr-vctk-accent-mini",
            "revision": "ceb854ae5018298bd1b5edb5983b78515ef8ded6",
        },
        type="AudioClassification",
        category="a2c",
        eval_splits=["train"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2019-11-13", "2019-11-13"),
        domains=["Spoken", "Speech"],
        task_subtypes=["Accent identification"],
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{yamagishi_cstr_2019,
  author = {Junichi Yamagishi and Christophe Veaux and Kirsten MacDonald},
  title = {CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92)},
  url = {https://api.semanticscholar.org/CorpusID:213060286},
  year = {2019},
}
""",
        superseded_by="CSTRVCTKAccentID.v2",
    )

    input_column_name: str = "audio"
    label_column_name: str = "accents"


class CSTRVCTKAccentIDV2(AbsTaskClassification):
    metadata = TaskMetadata(
        name="CSTRVCTKAccentID.v2",
        description="Accent classification from CSTR-VCTK dataset, a downsampled version of the original dataset recorded with 2 different microphones. Unlike the previous version, which trained and scored on the same speakers, no speaker is in both the train and test split. Accents with fewer than three speakers (Australian, British, New Zealand, Welsh and Unknown) are removed.",
        reference="https://datashare.ed.ac.uk/handle/10283/3443",
        dataset={
            "path": "Chamiln17/CSTRVCTKAccentID.v2",
            "revision": "46b6f64b58fec27b216fdb130ba784392be7f6e5",
        },
        type="AudioClassification",
        category="a2c",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="f1",
        date=("2019-11-13", "2019-11-13"),
        domains=["Spoken", "Speech"],
        task_subtypes=["Accent identification"],
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{yamagishi_cstr_2019,
  author = {Junichi Yamagishi and Christophe Veaux and Kirsten MacDonald},
  title = {CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92)},
  url = {https://api.semanticscholar.org/CorpusID:213060286},
  year = {2019},
}
""",
        adapted_from=["CSTRVCTKAccentID"],
    )

    input_column_name: str = "audio"
    label_column_name: str = "accents"
    samples_per_label = 32

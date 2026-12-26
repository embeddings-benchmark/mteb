from mteb.abstasks.task_metadata import TaskMetadata
from mteb.abstasks.text.bitext_mining import AbsTaskBitextMining


class DiaBLaBitextMining(AbsTaskBitextMining):
    metadata = TaskMetadata(
        name="DiaBlaBitextMining",
        dataset={
            "path": "mteb/DiaBlaBitextMining",
            "revision": "c458e9bf4306d6380604462926a38c34861b4d3b",
        },
        description="English-French Parallel Corpus. DiaBLa is an English-French dataset for the evaluation of Machine Translation (MT) for informal, written bilingual dialogue.",
        reference="https://inria.hal.science/hal-03021633",
        type="BitextMining",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs={
            "fr-en": ["fra-Latn", "eng-Latn"],
            "en-fr": ["eng-Latn", "fra-Latn"],
        },
        main_score="f1",
        date=("2016-01-01", "2017-12-31"),
        domains=["Social", "Written"],
        task_subtypes=[],
        license="cc-by-nc-sa-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@article{bawden_diabla_2021,
  author = {Bawden, Rachel and Bilinski, Eric and Lavergne, Thomas and Rosset, Sophie},
  journal = {Language Resources and Evaluation},
  number = {3},
  pages = {635--660},
  publisher = {Springer},
  title = {DiaBLa: a corpus of bilingual spontaneous written dialogues for machine translation},
  volume = {55},
  year = {2021},
}
""",
        superseded_by="DiaBlaBitextMining.v2",
    )


class DiaBLaBitextMiningV2(AbsTaskBitextMining):
    metadata = TaskMetadata(
        name="DiaBlaBitextMining.v2",
        dataset={
            "path": "mteb/DiaBlaBitextMining",
            "revision": "c458e9bf4306d6380604462926a38c34861b4d3b",
        },
        description="English-French Parallel Corpus. DiaBLa is an English-French dataset for the evaluation of Machine Translation (MT) for informal, written bilingual dialogue. Compared to the previous version, the en-fr subset goes from English to French instead of repeating fr-en, and pairs with a repeated or very short (3 characters or less) sentence are removed.",
        reference="https://inria.hal.science/hal-03021633",
        type="BitextMining",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs={
            "fr-en": ["fra-Latn", "eng-Latn"],
            "en-fr": ["eng-Latn", "fra-Latn"],
        },
        main_score="f1",
        date=("2016-01-01", "2017-12-31"),
        domains=["Social", "Written"],
        task_subtypes=[],
        license="cc-by-nc-sa-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@article{bawden_diabla_2021,
  author = {Bawden, Rachel and Bilinski, Eric and Lavergne, Thomas and Rosset, Sophie},
  journal = {Language Resources and Evaluation},
  number = {3},
  pages = {635--660},
  publisher = {Springer},
  title = {DiaBLa: a corpus of bilingual spontaneous written dialogues for machine translation},
  volume = {55},
  year = {2021},
}
""",
        adapted_from=["DiaBlaBitextMining"],
    )

    def dataset_transform(
        self,
        num_proc: int | None = None,
    ):
        for subset in self.hf_subsets:
            for split, ds in self.dataset[subset].items():
                seen_french, seen_english, kept = set(), set(), []
                for i, (french, english) in enumerate(
                    zip(ds["sentence1"], ds["sentence2"], strict=True)
                ):
                    if (
                        min(len(french), len(english)) <= 3
                        or french in seen_french
                        or english in seen_english
                    ):
                        continue
                    seen_french.add(french)
                    seen_english.add(english)
                    kept.append(i)
                cleaned = ds.select(kept)
                if subset == "en-fr":
                    # both subsets are stored as French to English
                    cleaned = cleaned.rename_columns(
                        {"sentence1": "sentence2", "sentence2": "sentence1"}
                    )
                self.dataset[subset][split] = cleaned

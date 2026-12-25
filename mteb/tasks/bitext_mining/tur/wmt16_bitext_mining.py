from mteb.abstasks.task_metadata import TaskMetadata
from mteb.abstasks.text.bitext_mining import AbsTaskBitextMining


class WMT16BitextMining(AbsTaskBitextMining):
    metadata = TaskMetadata(
        name="WMT16BitextMining",
        dataset={
            "path": "trmteb/wmt16_en_tr",
            "revision": "f8c4ccb4b939cc3274adb5006643311f1c7d5801",
        },
        description="Turkish-English bitext mining on the WMT16 news test set: for each Turkish sentence, find its "
        "English translation among the 3,000 test sentences.",
        reference="https://aclanthology.org/W16-2301/",
        type="BitextMining",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn", "eng-Latn"],
        main_score="f1",
        date=("2016-01-01", "2016-12-31"),
        domains=["News", "Written"],
        task_subtypes=[],
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{bojar_findings_2016,
  address = {Berlin, Germany},
  author = {Bojar, Ond{\v{r}}ej  and
Chatterjee, Rajen  and
Federmann, Christian  and
Graham, Yvette  and
Haddow, Barry  and
Huck, Matthias  and
Jimeno Yepes, Antonio  and
Koehn, Philipp  and
Logacheva, Varvara  and
Monz, Christof  and
Negri, Matteo  and
N{\'e}v{\'e}ol, Aur{\'e}lie  and
Neves, Mariana  and
Popel, Martin  and
Post, Matt  and
Rubino, Raphael  and
Scarton, Carolina  and
Specia, Lucia  and
Turchi, Marco  and
Verspoor, Karin  and
Zampieri, Marcos},
  booktitle = {Proceedings of the First Conference on Machine Translation: Volume 2, Shared Task Papers},
  doi = {10.18653/v1/W16-2301},
  pages = {131--198},
  publisher = {Association for Computational Linguistics},
  title = {Findings of the 2016 Conference on Machine Translation},
  year = {2016},
}
""",
        prompt="Retrieve parallel sentences.",
    )

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class SentiMixHinglishClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="SentiMixHinglishClassification",
        description="Hinglish tweets (Hindi-English code-mixed, mostly in Latin script) labelled as negative, neutral or positive, from the Hinglish data of SemEval-2020 Task 9 (SentiMix). Each tweet was labelled by two annotators proficient in Hindi and kept only if they agreed. User mentions, links, postal addresses and long numbers such as phone numbers are masked.",
        reference="https://aclanthology.org/2020.semeval-1.100/",
        dataset={
            "path": "sameerchoudhary67/SentiMixHinglishClassification",
            "revision": "7b718a867ecc87cce65a26344ef00c8abcf5a083",
        },
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["hin-Latn", "eng-Latn"],
        main_score="f1_weighted",
        # The paper gives no collection dates. The tweets were crawled with a word list taken from
        # arXiv:1803.06745 (March 2018), and the data was released on Zenodo on 2020-08-06.
        date=("2018-03-01", "2020-08-06"),
        domains=["Social", "Written"],
        task_subtypes=["Sentiment/Hate speech"],
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{patwa_semeval-2020_2020,
  address = {Barcelona (online)},
  author = {Patwa, Parth  and
Aguilar, Gustavo  and
Kar, Sudipta  and
Pandey, Suraj  and
PYKL, Srinivas  and
Gamb{\"a}ck, Bj{\"o}rn  and
Chakraborty, Tanmoy  and
Solorio, Thamar  and
Das, Amitava},
  booktitle = {Proceedings of the Fourteenth Workshop on Semantic Evaluation},
  doi = {10.18653/v1/2020.semeval-1.100},
  editor = {Herbelot, Aurelie  and
Zhu, Xiaodan  and
Palmer, Alexis  and
Schneider, Nathan  and
May, Jonathan  and
Shutova, Ekaterina},
  month = dec,
  pages = {774--790},
  publisher = {International Committee for Computational Linguistics},
  title = {{S}em{E}val-2020 Task 9: Overview of Sentiment Analysis of Code-Mixed Tweets},
  url = {https://aclanthology.org/2020.semeval-1.100/},
  year = {2020},
}
""",
    )

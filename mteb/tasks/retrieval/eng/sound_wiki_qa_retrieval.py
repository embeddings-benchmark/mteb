from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class SoundWikiQAAT2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="SoundWikiQAAT2TRetrieval",
        description="Find the Wikipedia passage that answers a question about what is heard in a recording, such as an "
        "instrument, an animal, a machine or a spoken language. The question does not say what is heard.",
        reference="https://huggingface.co/datasets/mteb/SoundWikiQAAT2TRetrieval",
        dataset={
            "path": "mteb/SoundWikiQAAT2TRetrieval",
            "revision": "1f5427ec056705cda99f20024cc94cac2b913ef1",
        },
        type="Any2AnyRetrieval",
        category="at2t",
        modalities=["audio", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        # start of Wikipedia to the newest article version used
        date=("2001-01-15", "2025-08-20"),
        domains=["Encyclopaedic", "Web", "Spoken"],
        task_subtypes=["Question Answering Retrieval"],
        # recordings CC0, CC BY 3.0 (FSD50K, per file) and CC BY 4.0 (FLEURS); passages CC BY-SA 4.0 (Wikipedia)
        license="multiple",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="multiple",
        bibtex_citation=r"""
@article{fonseca_fsd50k_2022,
  author = {Fonseca, Eduardo and Favory, Xavier and Pons, Jordi and Font, Frederic and Serra, Xavier},
  doi = {10.1109/TASLP.2021.3133208},
  journal = {IEEE/ACM Transactions on Audio, Speech, and Language Processing},
  keywords = {Videos;Task analysis;Labeling;Vocabulary;Speech recognition;Ontologies;Benchmark testing;Audio dataset;sound event;recognition;classification;tagging;data collection;environmental sound},
  number = {},
  pages = {829-852},
  title = {FSD50K: An Open Dataset of Human-Labeled Sound Events},
  volume = {30},
  year = {2022},
}

@inproceedings{conneau_fleurs_2023,
  author = {Conneau, Alexis and Ma, Min and Khanuja, Simran and Zhang, Yu and Axelrod, Vera and Dalmia, Siddharth and Riesa, Jason and Rivera, Clara and Bapna, Ankur},
  booktitle = {2022 IEEE Spoken Language Technology Workshop (SLT)},
  organization = {IEEE},
  pages = {798--805},
  title = {Fleurs: Few-shot learning evaluation of universal representations of speech},
  year = {2023},
}
""",
        prompt={
            "query": "Given a recording and a question about what is heard in it, retrieve the passage that answers the question."
        },
    )

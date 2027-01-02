from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class PhotoThingSoundIT2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="PhotoThingSoundIT2ARetrieval",
        description=(
            "Find a sound of the thing in a photo. The query is a photo of a vehicle, animal, instrument or household "
            "object and a short request such as 'its horn or whistle' or 'opening or being opened'. The documents "
            "are Freesound recordings from FSD50K, including other sounds of the same thing and the same kind of sound "
            "of other things."
        ),
        dataset={
            "path": "mteb/PhotoThingSoundIT2ARetrieval",
            "revision": "c6faf2fbdcd581a44ea659dd9eb032401ade20a1",
        },
        category="it2a",
        modalities=["audio", "image", "text"],
        # upload of the oldest and the newest recording on Freesound
        date=("2005-04-18", "2018-07-01"),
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
""",
        prompt={
            "query": "Given a photo of a thing and a kind of sound, retrieve recordings of that thing making that sound."
        },
        reference="https://doi.org/10.5281/zenodo.4060432",
        type="Any2AnyRetrieval",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        domains=["AudioScene", "Web"],
        task_subtypes=["Environment Sound Retrieval"],
        # CC0, CC BY 3.0 (recordings) and CC BY 2.0 (photos), per file in attribution.csv
        license="multiple",
        # from titles, tags and labels
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="created",
    )

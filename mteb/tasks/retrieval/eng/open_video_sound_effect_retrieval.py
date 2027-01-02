from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class OpenVideoSoundEffectVT2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="OpenVideoSoundEffectVT2ARetrieval",
        description=(
            "Retrieve sound recordings for a silent video of an animal, vehicle or musical "
            "instrument. A short text says which sound of it is wanted, for example its horn or "
            "one single note, but does not name the subject. The videos are from YFCC100M, the "
            "sounds are other recordings from Freesound (FSD50K)."
        ),
        reference="https://arxiv.org/abs/2010.00475",
        dataset={
            "path": "mteb/OpenVideoSoundEffectVT2ARetrieval",
            "revision": "788a92f496f6f50698168bc619951835ed188ee5",
        },
        type="Any2AnyRetrieval",
        category="vt2a",
        modalities=["audio", "text", "video"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        # oldest video; the newest sound was uploaded no later than this, judging by its Freesound id
        date=("2008-03-30", "2018-07-01"),
        domains=["Web"],
        task_subtypes=[],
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

@article{thomee_yfcc100m_2016,
  author = {Thomee, Bart and Shamma, David A. and Friedland, Gerald and Elizalde, Benjamin and Ni, Karl and Poland, Douglas and Borth, Damian and Li, Li-Jia},
  journal = {Communications of the ACM},
  number = {2},
  pages = {64--73},
  title = {{YFCC100M}: The New Data in Multimedia Research},
  volume = {59},
  year = {2016},
}
""",
        prompt={
            "query": "Given a silent video and a text, retrieve recordings of the sound that the text asks for, made by the animal, vehicle or instrument in the video."
        },
    )

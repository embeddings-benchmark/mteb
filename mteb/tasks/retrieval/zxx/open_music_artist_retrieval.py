from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class OpenMusicArtistA2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="OpenMusicArtistA2ARetrieval",
        description="Find other music by the artist of a 15 second clip. The right answers are always from other albums than the query. The tracks are from the Free Music Archive (FMA dataset) and all have an open license.",
        reference="https://github.com/mdeff/fma",
        dataset={
            "path": "mteb/OpenMusicArtistA2ARetrieval",
            "revision": "efc603ebf32e8306e5e8d7a5d3c89367aee70786",
        },
        type="Any2AnyRetrieval",
        category="a2a",
        modalities=["audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("2009-01-02", "2017-03-30"),
        domains=["Music"],
        task_subtypes=[],
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{defferrard_fma_2017,
  archiveprefix = {arXiv},
  author = {Defferrard, Micha\"el and Benzi, Kirell and Vandergheynst, Pierre and Bresson, Xavier},
  booktitle = {18th International Society for Music Information Retrieval Conference (ISMIR)},
  eprint = {1612.01840},
  title = {{FMA}: A Dataset for Music Analysis},
  url = {https://arxiv.org/abs/1612.01840},
  year = {2017},
}
""",
        prompt={"query": "Find other music by the same artist."},
    )

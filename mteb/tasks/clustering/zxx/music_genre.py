from mteb.abstasks import AbsTaskClustering
from mteb.abstasks.task_metadata import TaskMetadata


class MusicGenreClustering(AbsTaskClustering):
    label_column_name: str = "label"
    metadata = TaskMetadata(
        name="MusicGenreClustering",
        description="Clustering music recordings in 9 different genres.",
        reference="https://ismir2005.ismir.net/proceedings/2117.pdf",
        dataset={
            "path": "mteb/music-genre",
            "revision": "eb78950d473b87812357c207bae9c36779383e09",
        },
        type="AudioClustering",
        category="a2a",
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="v_measure",
        date=("2005-01-01", "2005-12-31"),
        domains=["Music"],
        task_subtypes=["Music Clustering"],
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{homburg_benchmark_2005,
  author = {Homburg, Helge and Mierswa, Ingo and M{\"o}ller, B{\"u}lent and Morik, Katharina and Wurst, Michael},
  booktitle = {ISMIR},
  pages = {528--531},
  title = {A Benchmark Dataset for Audio Classification and Clustering.},
  url = {https://ismir2005.ismir.net/proceedings/2117.pdf},
  year = {2005},
}
""",
    )
    max_fraction_of_documents_to_embed = None
    input_column_name: str = "audio"

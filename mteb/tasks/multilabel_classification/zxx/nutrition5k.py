from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mteb.abstasks import AbsTaskMultilabelClassification
from mteb.abstasks.task_metadata import TaskMetadata


class Nutrition5kFoodMultilabelClassification(AbsTaskMultilabelClassification):
    metadata = TaskMetadata(
        name="Nutrition5kFoodMultilabelClassification",
        description="Find which of 32 foods, such as broccoli, rice or chicken, are on a plate from a photo taken from above.",
        reference="https://github.com/google-research-datasets/Nutrition5k",
        dataset={
            "path": "mteb/Nutrition5kFoodMultilabelClassification",
            "revision": "6e2e0b1600cbd7f0c8e1cf08c7c85966ffcfbc93",
        },
        type="ImageClassification",
        category="i2c",
        modalities=["image"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="lrap",
        # first and last scan, from the time stamps in the dish ids
        date=("2019-04-29", "2019-09-16"),
        domains=["Scene"],
        task_subtypes=["Object recognition"],
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{thames_nutrition5k_2021,
  author = {Thames, Quin and Karpur, Arjun and Norris, Wade and Xia, Fangting and Panait, Liviu and Weyand, Tobias and Sim, Jack},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages = {8903--8911},
  title = {Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food},
  year = {2021},
}
""",
    )
    input_column_name: str = "image"
    label_column_name: str = "labels"
    samples_per_label = 16
    n_experiments = 5
    # without scaling, the score depends on the length of the embeddings: normalized ones get almost no positive predictions
    evaluator_model = MultiOutputClassifier(
        estimator=make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    )

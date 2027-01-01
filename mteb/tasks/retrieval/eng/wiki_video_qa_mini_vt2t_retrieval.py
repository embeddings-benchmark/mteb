from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class WikiVideoQAMiniVT2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="WikiVideoQAMiniVT2TRetrieval",
        description=(
            "Retrieve the Wikipedia passage that answers a question about the subject of a short "
            "silent video. The question does not name the subject, for example 'What is the "
            "wingspan range of this bird?', and passages about other subjects answer the same kind "
            "of question. A small, filtered version of WikiVideoQA (validation and test splits) with "
            "passages instead of whole articles, and only source videos up to 60 seconds (clipped to 30 seconds)."
        ),
        reference="https://arxiv.org/abs/2612.04507",
        dataset={
            "path": "mteb/WikiVideoQAMiniVT2TRetrieval",
            "revision": "b46cc1f476e012faa39d81c74077e30870b4b9a3",
        },
        type="Any2AnyRetrieval",
        category="vt2t",
        modalities=["video", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        # start of Wikipedia to the article versions that were used
        date=("2001-01-15", "2026-12-30"),
        domains=["Encyclopaedic"],
        task_subtypes=["Question answering"],
        license="multiple",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="multiple",
        bibtex_citation=r"""
@article{morini_wikivideoqa_2026,
  author = {Morini, Marco and Poppi, Tobia and Sarto, Sara and Schiffers, Florian and Cucchiara, Rita and Cornia, Marcella and Baraldi, Lorenzo},
  journal = {arXiv preprint arXiv:2612.04507},
  title = {WikiVideoQA: Linking Videos to Encyclopedic Knowledge},
  url = {https://arxiv.org/abs/2612.04507},
  year = {2026},
}
""",
        prompt={
            "query": "Given a video and a question about its subject, retrieve the Wikipedia passage that answers the question."
        },
    )

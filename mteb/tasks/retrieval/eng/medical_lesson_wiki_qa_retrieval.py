from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class MedicalLessonWikiQAVAT2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="MedicalLessonWikiQAVAT2TRetrieval",
        description="Find the Wikipedia passage that answers a question about the illness explained in a clip. The clips "
        "are 30-second parts of narrated medical lessons with drawings. The question, such as 'How is this usually "
        "treated?', does not name the illness.",
        reference="https://commons.wikimedia.org/wiki/Category:Videos_from_Osmosis",
        dataset={
            "path": "mteb/MedicalLessonWikiQAVAT2TRetrieval",
            "revision": "e63314573e7de1d06482e29fa4be3f698c90faa1",
        },
        type="Any2AnyRetrieval",
        category="vat2t",
        modalities=["video", "audio", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        # start of Wikipedia to the newest article version used
        date=("2001-01-15", "2025-08-20"),
        domains=["Medical", "Encyclopaedic", "Academic", "Spoken"],
        task_subtypes=["Question Answering Retrieval"],
        # videos CC BY-SA 4.0 (Osmosis), passages CC BY-SA 4.0 (Wikipedia)
        license="cc-by-sa-4.0",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="multiple",
        bibtex_citation=None,
        prompt={
            "query": "Given a clip of a medical lesson and a question about the illness in it, retrieve the passage that answers the question."
        },
    )

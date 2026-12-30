from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class SpokenTranslationAT2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="SpokenTranslationAT2ARetrieval",
        description=(
            "Find the spoken translation of a spoken sentence. The query is a recording in one of 16 languages and "
            "the question 'How do you say this in Spanish?', with one of the other 15 languages. The documents "
            "are recordings of the same sentences in all 16 languages, read by other people. The recordings are of "
            "168 short sentences (at most 21 words in English) of the 350 in the test split of FLEURS."
        ),
        reference="https://arxiv.org/abs/2205.12446",
        dataset={
            "path": "mteb/SpokenTranslationAT2ARetrieval",
            "revision": "4d5834de974f9dcdd3a502f53211f331e58c6934",
        },
        type="Any2AnyRetrieval",
        category="at2a",
        modalities=["audio", "text"],
        eval_splits=["test"],
        eval_langs=[
            "ara-Arab",
            "cmn-Hans",
            "deu-Latn",
            "eng-Latn",
            "fra-Latn",
            "hin-Deva",
            "ind-Latn",
            "ita-Latn",
            "jpn-Jpan",
            "kor-Hang",
            "por-Latn",
            "rus-Cyrl",
            "spa-Latn",
            "swh-Latn",
            "tur-Latn",
            "vie-Latn",
        ],
        main_score="ndcg_at_10",
        # FLEURS does not say when it was recorded: from the FLoRes-101 paper (the sentences) to the FLEURS paper
        date=("2021-06-06", "2022-05-25"),
        domains=["Spoken", "News", "Non-fiction", "Encyclopaedic"],
        task_subtypes=["Speech Retrieval"],
        license="cc-by-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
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
            "query": "Given a spoken sentence and a target language, retrieve the recording of its translation in that language."
        },
    )

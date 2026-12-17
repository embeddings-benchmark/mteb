from mteb.abstasks.aggregate_task_metadata import AggregateTaskMetadata
from mteb.abstasks.aggregated_task import AbsTaskAggregate
from mteb.tasks.retrieval import (
    CQADupstackAndroidRetrieval,
    CQADupstackAndroidRetrievalV2,
    CQADupstackEnglishRetrieval,
    CQADupstackEnglishRetrievalV2,
    CQADupstackGamingRetrieval,
    CQADupstackGamingRetrievalV2,
    CQADupstackGisRetrieval,
    CQADupstackGisRetrievalV2,
    CQADupstackMathematicaRetrieval,
    CQADupstackMathematicaRetrievalV2,
    CQADupstackPhysicsRetrieval,
    CQADupstackPhysicsRetrievalV2,
    CQADupstackProgrammersRetrieval,
    CQADupstackProgrammersRetrievalV2,
    CQADupstackStatsRetrieval,
    CQADupstackStatsRetrievalV2,
    CQADupstackTexRetrieval,
    CQADupstackTexRetrievalV2,
    CQADupstackUnixRetrieval,
    CQADupstackUnixRetrievalV2,
    CQADupstackWebmastersRetrieval,
    CQADupstackWebmastersRetrievalV2,
    CQADupstackWordpressRetrieval,
    CQADupstackWordpressRetrievalV2,
)

task_list_cqa = [
    CQADupstackAndroidRetrieval(),
    CQADupstackEnglishRetrieval(),
    CQADupstackGamingRetrieval(),
    CQADupstackGisRetrieval(),
    CQADupstackMathematicaRetrieval(),
    CQADupstackPhysicsRetrieval(),
    CQADupstackProgrammersRetrieval(),
    CQADupstackStatsRetrieval(),
    CQADupstackTexRetrieval(),
    CQADupstackUnixRetrieval(),
    CQADupstackWebmastersRetrieval(),
    CQADupstackWordpressRetrieval(),
]

task_list_cqa_v2 = [
    CQADupstackAndroidRetrievalV2(),
    CQADupstackEnglishRetrievalV2(),
    CQADupstackGamingRetrievalV2(),
    CQADupstackGisRetrievalV2(),
    CQADupstackMathematicaRetrievalV2(),
    CQADupstackPhysicsRetrievalV2(),
    CQADupstackProgrammersRetrievalV2(),
    CQADupstackStatsRetrievalV2(),
    CQADupstackTexRetrievalV2(),
    CQADupstackUnixRetrievalV2(),
    CQADupstackWebmastersRetrievalV2(),
    CQADupstackWordpressRetrievalV2(),
]


class CQADupstackRetrieval(AbsTaskAggregate):
    metadata = AggregateTaskMetadata(
        name="CQADupstackRetrieval",
        description="CQADupStack: A Benchmark Data Set for Community Question-Answering Research",
        reference="http://nlp.cis.unimelb.edu.au/resources/cqadupstack/",
        tasks=task_list_cqa,
        main_score="ndcg_at_10",
        type="Retrieval",  # since everything is retrieval - otherwise it would be "Aggregated"
        eval_splits=["test"],
        superseded_by="CQADupstackRetrieval.v2",
        bibtex_citation=r"""
@inproceedings{hoogeveen_cqadupstack_2015,
  acmid = {2838934},
  address = {New York, NY, USA},
  articleno = {3},
  author = {Hoogeveen, Doris and Verspoor, Karin M. and Baldwin, Timothy},
  booktitle = {Proceedings of the 20th Australasian Document Computing Symposium (ADCS)},
  doi = {10.1145/2838931.2838934},
  isbn = {978-1-4503-4040-3},
  location = {Parramatta, NSW, Australia},
  numpages = {8},
  pages = {3:1--3:8},
  publisher = {ACM},
  series = {ADCS '15},
  title = {CQADupStack: A Benchmark Data Set for Community Question-Answering Research},
  url = {http://doi.acm.org/10.1145/2838931.2838934},
  year = {2015},
}
""",
    )


class CQADupstackRetrievalV2(AbsTaskAggregate):
    metadata = AggregateTaskMetadata(
        name="CQADupstackRetrieval.v2",
        description=(
            "CQADupStack: A Benchmark Data Set for Community Question-Answering Research. "
            "Version 2 removes Stack Exchange 'Possible Duplicate:' moderator notices "
            "from candidate documents to prevent target-query title leakage."
        ),
        reference="http://nlp.cis.unimelb.edu.au/resources/cqadupstack/",
        tasks=task_list_cqa_v2,
        main_score="ndcg_at_10",
        type="Retrieval",  # since everything is retrieval - otherwise it would be "Aggregated"
        eval_splits=["test"],
        adapted_from=["CQADupstackRetrieval"],
        bibtex_citation=CQADupstackRetrieval.metadata.bibtex_citation,
    )

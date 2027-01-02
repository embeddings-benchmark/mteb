from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class SWEBenchLiveRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="SWEBenchLiveRetrieval",
        description="A repository-level code retrieval task based on SWE-bench-Live, a continuously updated set of real GitHub issues from Python repositories. Each query is a GitHub issue description and is evaluated only against the files of its own repository snapshot (provided through the top_ranked subset), which together form the corpus. The relevant documents are the files modified by the reference solution.",
        reference="https://huggingface.co/datasets/SWE-bench-Live/SWE-bench-Live",
        dataset={
            "path": "mteb/SWEBenchLiveRetrieval",
            "revision": "07906be7a15b8b738a39cb8a54e2aa7022ba866b",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn", "python-Code"],
        main_score="ndcg_at_10",
        date=("2021-07-22", "2025-09-02"),
        domains=["Programming", "Written"],
        task_subtypes=["Code retrieval"],
        license="mit",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        prompt={
            "query": "Given a GitHub issue, retrieve the repository files that need to be modified to resolve the issue."
        },
        bibtex_citation=r"""
@inproceedings{zhang_swe-bench_2025,
  author = {Zhang, Linghao and He, Shilin and Zhang, Chaoyun and Kang, Yu and Li, Bowen and Xie, Chengxing and Wang, Junhao and Wang, Maoquan and Huang, Yufan and Fu, Shengyu and Nallipogu, Elsie and Lin, Qingwei and Dang, Yingnong and Rajmohan, Saravan and Zhang, Dongmei},
  booktitle = {Advances in Neural Information Processing Systems 38},
  collection = {NeurIPS 2025},
  doi = {10.52202/085713-4923},
  pages = {163347–163372},
  publisher = {Neural Information Processing Systems Foundation, Inc. (NeurIPS)},
  series = {NeurIPS 2025},
  title = {SWE-bench Goes Live!},
  url = {https://doi.org/10.52202/085713-4923},
  year = {2025},
}
""",
    )

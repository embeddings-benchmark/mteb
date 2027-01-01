from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class MathlibQRRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="MathlibQRRetrieval",
        description=(
            "MathlibQR: find the Lean 4 Mathlib declaration that a search query describes. Formalization experts "
            "wrote up to six queries per declaration (Lean-flavoured, LaTeX, plain English, slogan, nickname and "
            "special case). The test split is the authors' shared subset of 810 queries over 171 declarations, used "
            "for Table 1 of the paper, each with one relevant document. The corpus is all 310,579 declarations of "
            "Mathlib v4.28.0-rc1, each rendered as in the authors' index: an instruction header, an LLM-written "
            "informal name and description, and the Lean name and type."
        ),
        reference="https://arxiv.org/abs/2605.13137",
        dataset={
            "path": "prasanth-kumar/MathlibQR",
            "revision": "5c2ba94d981ff6a45322d492860357610e4df71d",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2026-01-26", "2026-05-13"),
        domains=["Academic", "Programming", "Written"],
        task_subtypes=[],
        license="apache-2.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="multiple",
        bibtex_citation=r"""
@misc{gao_leansearch_2026,
  archiveprefix = {arXiv},
  author = {Guoxiong Gao and Zeming Sun and Jiedong Jiang and Yutong Wang and Jingda Xu and Peihao Wu and Bryan Dai and Bin Dong},
  eprint = {2605.13137},
  primaryclass = {cs.IR},
  title = {LeanSearch v2: Global Premise Retrieval for Lean 4 Theorem Proving},
  url = {https://arxiv.org/abs/2605.13137},
  year = {2026},
}
""",
        # The retrieval instruction of LeanSearch v2:
        # https://github.com/frenzymath/LeanSearch-v2/blob/94f4888cbaf9f4322535755f86cbac690ec18080/src/leansearchv2/pipeline.py#L33-L40
        prompt={
            "query": "Retrieve the informal + formal representation of items in Mathlib4 that is mathematically relevant to the query. If the query ask for theorem or lemma, you shall try to find the entry that starts with theorem. If the query ask for a definition, you shall try to find the entry that starts with either definition or instance."
        },
    )

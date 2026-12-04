"""Shared pieces of the ShotBench tasks (annotations from the upstream repository, media from its tar archives)."""

from __future__ import annotations

import ast
import csv
import json
import pathlib
from collections import Counter

from huggingface_hub import hf_hub_download

REPO = "Vchitect/ShotBench"
REVISION = "03c0ce17a9a8c77ecfdd7f4c66c534c23bd7b596"
MIN_PER_CLASS = 10  # classes with fewer rows cannot be split into train and test

BIBTEX = r"""
@misc{liu_shotbench_2025,
  archiveprefix = {arXiv},
  author = {Liu, Hongbo and He, Jingwen and Jin, Yi and Zheng, Dian and Dong, Yuhao and Zhang, Fan and Huang, Ziqi and He, Yinan and Li, Yangguang and Chen, Weichao and Qiao, Yu and Ouyang, Wanli and Zhao, Shengjie and Liu, Ziwei},
  eprint = {2506.21356},
  primaryclass = {cs.CV},
  title = {ShotBench: Expert-Level Cinematic Understanding in Vision-Language Models},
  url = {https://arxiv.org/abs/2506.21356},
  year = {2025},
}
"""


def labelled_rows(category: str) -> list[dict]:
    """Rows of one ShotBench dimension as {path, label}, one clean class per row.

    The gold label of a multiple-choice row is its correct option. Rows whose answer lists several
    terms ("Close Up, Medium Close Up", "Pan left and Tilt up", "Firstly ...") and classes with fewer than
    MIN_PER_CLASS rows are dropped, and the remaining answers are normalised (case, trailing dot).
    """
    tsv = hf_hub_download(REPO, "test.tsv", repo_type="dataset", revision=REVISION)
    with pathlib.Path(tsv).open(newline="", encoding="utf-8") as f:
        rows = [
            r for r in csv.DictReader(f, delimiter="\t") if r["category"] == category
        ]
    out = []
    for row in rows:
        answer = json.loads(row["options"])[row["answer"]].strip().rstrip(".").lower()
        if any(sep in answer for sep in (",", " and ", " then ", "firstly")):
            continue
        out.append({"path": ast.literal_eval(row["path"])[0], "label": answer})
    counts = Counter(r["label"] for r in out)
    return [r for r in out if counts[r["label"]] >= MIN_PER_CLASS]

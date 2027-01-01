from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_COMMON_METADATA = dict(
    type="Any2AnyReranking",
    category="at2t",
    modalities=["audio", "text"],
    eval_splits=["test"],
    eval_langs=["eng-Latn"],
    main_score="accuracy",
    date=("2025-08-19", "2025-08-19"),
    domains=["AudioScene", "Spoken", "Music"],
    task_subtypes=["Question answering"],
    license="cc-by-nc-4.0",
    annotations_creators="expert-annotated",
    dialect=[],
    sample_creation="created",
    bibtex_citation=r"""
@article{kumar_mmau-pro_2025,
  author = {Kumar, Sonal and Sedláček, Šimon and Lokegaonkar, Vaibhavi and López, Fernando and Yu, Wenyi and Anand, Nishit and Ryu, Hyeonggon and Chen, Lichang and Plička, Maxim and Hlaváček, Miroslav and Ellingwood, William Fineas and Udupa, Sathvik and Hou, Siyuan and Ferner, Allison and Barahona, Sara and Bolaños, Cecilia and Rahi, Satish and Herrera-Alarcón, Laura and Dixit, Satvik and Patil, Siddhi and Deshmukh, Soham and Koroshinadze, Lasha and Liu, Yao and Garcia Perera, Leibny Paola and Zanou, Eleni and Stafylakis, Themos and Chung, Joon Son and Harwath, David and Zhang, Chao and Manocha, Dinesh and Lozano-Diez, Alicia and Kesiraju, Santosh and Ghosh, Sreyan and Duraiswami, Ramani},
  doi = {10.1609/aaai.v40i27.39430},
  issn = {2159-5399},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  month = {Mar},
  number = {27},
  pages = {22688–22697},
  publisher = {Association for the Advancement of Artificial Intelligence (AAAI)},
  title = {MMAU-Pro: A Challenging and Comprehensive Benchmark for Holistic Evaluation of Audio General Intelligence},
  url = {https://doi.org/10.1609/aaai.v40i27.39430},
  volume = {40},
  year = {2026},
}
""",
    is_public=True,
)


class MMAUProAT2TReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="MMAUProAT2TReranking",
        description=(
            "Audio+text-to-text multiple-choice question answering on MMAU-Pro. "
            "Given one real-world audio clip (speech, sound, music or a mix) and "
            "a written question, rank the source answer options. Uses all 4,133 "
            "single-audio, closed-ended items whose answer is one of the options. "
            "Most items have four options and some have between 2 and 11, so the "
            "expected chance accuracy is 0.258. Clips run from 1.5 seconds to 10 "
            "minutes and almost half are longer than 60 seconds, so the score "
            "also depends on how much audio a model can take in. In the 289 "
            "voice-chat items the question is spoken in the clip and the written "
            "question is a generic instruction. 194 templated trend items can be "
            "answered from the question wording alone and are kept to stay close "
            "to the source. The 321 spatial items ask where a sound or speaker is "
            "(left, right, front, behind), but MTEB averages the channels of "
            "stereo clips to mono, so the cue is lost as evaluated; their options "
            "are put in sentence case because the source capitalises only the "
            "answer. Open-ended, instruction-following and multi-audio items are "
            "excluded. "
            "MMAUProMiniAT2TReranking is the subset with clips of at most 60 "
            "seconds."
        ),
        reference="https://doi.org/10.1609/aaai.v40i27.39430",
        dataset={
            "path": "omkar334/MMAU-Pro-AT2T-Reranking-Full",
            "revision": "7ff92af28f80fa0792bd303e13a7ae31ca6fd4b8",
        },
        **_COMMON_METADATA,
    )


class MMAUProMiniAT2TReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="MMAUProMiniAT2TReranking",
        description=(
            "Audio+text-to-text multiple-choice question answering on MMAU-Pro. "
            "Given one real-world audio clip (speech, sound, music or a mix) and "
            "a written question, rank the source answer options. This is a mini "
            "version of MMAUProAT2TReranking: the 2,402 of its 4,133 items whose "
            "clip is at most 60 seconds long, with the same questions, options "
            "and audio. The expected chance accuracy is 0.264. It includes all "
            "321 spatial items, whose left/right cues are lost in the mono "
            "downmix MTEB applies to stereo clips."
        ),
        reference="https://doi.org/10.1609/aaai.v40i27.39430",
        dataset={
            "path": "omkar334/MMAU-Pro-AT2T-Reranking",
            "revision": "967377d13fdb2609eae25bf3d40a59e9b3755ce3",
        },
        **_COMMON_METADATA,
    )

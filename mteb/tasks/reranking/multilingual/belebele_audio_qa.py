from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_LANGUAGES = [
    "afr_Latn",
    "amh_Ethi",
    "arz_Arab",
    "asm_Beng",
    "azj_Latn",
    "ben_Beng",
    "bul_Cyrl",
    "cat_Latn",
    "ceb_Latn",
    "ces_Latn",
    "dan_Latn",
    "deu_Latn",
    "ell_Grek",
    "eng_Latn",
    "est_Latn",
    "fin_Latn",
    "fra_Latn",
    "guj_Gujr",
    "hau_Latn",
    "heb_Hebr",
    "hin_Deva",
    "hun_Latn",
    "hye_Armn",
    "ibo_Latn",
    "ind_Latn",
    "isl_Latn",
    "ita_Latn",
    "jav_Latn",
    "jpn_Jpan",
    "kat_Geor",
    "kaz_Cyrl",
    "kea_Latn",
    "khk_Cyrl",
    "khm_Khmr",
    "kor_Hang",
    "lit_Latn",
    "lug_Latn",
    "luo_Latn",
    "lvs_Latn",
    "mal_Mlym",
    "mkd_Cyrl",
    "mya_Mymr",
    "nld_Latn",
    "nob_Latn",
    "npi_Deva",
    "ory_Orya",
    "pan_Guru",
    "pbt_Arab",
    "pes_Arab",
    "pol_Latn",
    "por_Latn",
    "ron_Latn",
    "rus_Cyrl",
    "slk_Latn",
    "slv_Latn",
    "sna_Latn",
    "snd_Arab",
    "spa_Latn",
    "srp_Cyrl",
    "swe_Latn",
    "swh_Latn",
    "tam_Taml",
    "tel_Telu",
    "tgk_Cyrl",
    "tgl_Latn",
    "tha_Thai",
    "tur_Latn",
    "urd_Arab",
    "vie_Latn",
    "wol_Latn",
    "xho_Latn",
    "yor_Latn",
    "zho_Hans",
]


class BelebeleAT2TReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="BelebeleAT2TReranking",
        description=(
            "2M-Belebele listening comprehension as audio+text-to-text "
            "multiple-choice question answering. Given the recording of a "
            "FLORES-200 passage read aloud and a written Belebele question in "
            "the same language, rank the four original written answer options. "
            "Covers the 73 languages of the 2M-Belebele speech release with "
            "about 900 questions on 488 passages each. The passage audio is the "
            "first released take of each sentence (from FLEURS or new Meta "
            "recordings) concatenated in order, so speakers can change between "
            "sentences. Questions about the same passage share its recording. "
            "Spoken questions and answers are not used."
        ),
        reference="https://aclanthology.org/2025.findings-acl.569/",
        dataset={
            "path": "omkar334/BelebeleAT2TReranking",
            "revision": "5107d2d1f5322c27b01246b76ad9ae4a845edb56",
        },
        type="Any2AnyReranking",
        category="at2t",
        modalities=["audio", "text"],
        eval_splits=["test"],
        eval_langs={lang: [lang.replace("_", "-")] for lang in _LANGUAGES},
        main_score="accuracy",
        date=("2022-05-25", "2024-12-17"),
        domains=["Spoken", "News", "Encyclopaedic", "Web"],
        task_subtypes=["Question answering"],
        license="cc-by-sa-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="human-translated",
        bibtex_citation=r"""
@inproceedings{costa-jussa_2m-belebele_2025,
  address = {Vienna, Austria},
  author = {Costa-juss{\`a}, Marta R. and Yu, Bokai and Andrews, Pierre and Alastruey, Belen and Camgoz, Necati Cihan and Chuang, Joe and Maillard, Jean and Ropers, Christophe and Turkatenko, Arina and Wood, Carleigh},
  booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2025},
  editor = {Che, Wanxiang and Nabende, Joyce and Shutova, Ekaterina and Pilehvar, Mohammad Taher},
  month = {jul},
  doi = {10.18653/v1/2025.findings-acl.569},
  pages = {10893--10904},
  publisher = {Association for Computational Linguistics},
  title = {2{M}-{BELEBELE}: Highly Multilingual Speech and {A}merican {S}ign {L}anguage Comprehension Dataset},
  url = {https://aclanthology.org/2025.findings-acl.569/},
  year = {2025},
}
""",
        is_public=True,
    )

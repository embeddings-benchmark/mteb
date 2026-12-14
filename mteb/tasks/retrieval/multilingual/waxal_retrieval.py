from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

# Keys are WAXAL's own directory names; values are ISO 639-3 plus the script the
# transcriptions use. Two of WAXAL's short names collide with unrelated ISO codes and
# are deliberately not passed through - see the comments on `mas` and `sog`.
_WAXAL_LANGS = {
    "ach": ["ach-Latn"],  # Acholi
    "aka": ["aka-Latn"],  # Akan
    "ewe": ["ewe-Latn"],  # Ewe
    "ful": ["ful-Latn"],  # Fula
    "lin": ["lin-Latn"],  # Lingala
    "lug": ["lug-Latn"],  # Luganda
    # WAXAL's "mas" is Masaaba (Lumasaaba, Uganda), not Maasai; ISO 639-3 `mas` is Maasai
    "mas": ["myx-Latn"],
    "mlg": ["mlg-Latn"],  # Malagasy
    "nyn": ["nyn-Latn"],  # Nyankole
    "orm": ["orm-Latn"],  # Oromo, written in Latin (Qubee)
    "sna": ["sna-Latn"],  # Shona
    # WAXAL's "sog" is Soga (Lusoga, Uganda); ISO 639-3 `sog` is Sogdian, an extinct
    # Iranian language, so the Lusoga code `xog` is used instead
    "sog": ["xog-Latn"],
}

_BIBTEX = r"""
@inproceedings{diack_waxal_2026,
  author = {Diack, Abdoulaye and Nelson, Perry and MohamedKhair, MohamedElfatih and Brempong, Emmanuel Asiedu and Venugopalan, Subhashini and Siyavora, Tavonga and Dube, Vusumuzi and Agbesi, Kwaku and Nakalembe, Angela and Hickey, Jason and Okonkwo, Uche and Bapna, Abhishek and Wiafe, Isaac and Helegah, Raynard Dodzi and Atsakpo, Elikem Doe and Nutrokpor, Charles and Winful, Fiifi Baffoe Payin and Solaga, Kafui Kwashie and Abdulai, Jamal-Deen and Ekpezu, Akon Obu and Niyonkuru, Audace and Rutunda, Samuel and Ishimwe, Boris and Melese, Michael and Bainomugisha, Engineer and Nakatumba-Nabende, Joyce and Katumba, Andrew and Babirye, Claire and Mukiibi, Jonathan and Kimani, Vincent and Kibacia, Samuel and Maina, James and Emmah, Fridah and Shekarau, Ahmed Ibrahim and Adamu, Ibrahim Shehu and Abdullahi, Yusuf and Lakougna, Howard and Niane, Kode and MacDonald, Bob and Rao, Pooja and Shemtov, Hadar and Mireku, Prince and Walcott-Bryant, Aisha and Cisse, Moustapha and Hassidim, Avinatan and Dean, Jeff and Matias, Yossi},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems Evaluations and Datasets Track},
  title = {{WAXAL}: A Large-Scale Multilingual African Language Speech Corpus},
  url = {https://openreview.net/forum?id=DRVbx9ZqCB},
  year = {2026},
}
"""

_DESCRIPTION = (
    "Multilingual speech-text retrieval over WAXAL, a corpus of image-prompted natural "
    "speech in Sub-Saharan African languages. Most of these languages have no presence in "
    "mteb's existing multilingual audio tasks, which cover mainly European and South/East "
    "Asian languages. Each subset is scored against its own pool. Rows come from WAXAL's "
    "speaker-disjoint v2 test and validation splits, so no speaker appears in v2 train. "
    "Transcripts with "
    "annotation markers or corrupted characters, clips outside 1 to 30 seconds, and clips "
    "whose speaking rate is implausible for their transcript are dropped. Up to 300 "
    "utterances per language in a fixed hash order, at most 15 per speaker, each "
    "transcription once. WAXAL is mixed CC-BY-4.0 and CC-BY-SA-4.0, so the derived set is "
    "CC-BY-SA-4.0. Construction script: scripts/data/waxal_retrieval/create_data.py."
)


class WaxalA2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="WaxalA2TRetrieval",
        description=f"{_DESCRIPTION} Retrieve the transcription of a spoken utterance.",
        reference="https://openreview.net/forum?id=DRVbx9ZqCB",
        dataset={
            "path": "vnahata/waxal-audio-text-retrieval",
            "revision": "0b1dd37a9083d83a1958e2ff1eeb33e45fd44910",
        },
        type="Any2AnyRetrieval",
        category="a2t",
        eval_splits=["test"],
        eval_langs=_WAXAL_LANGS,
        main_score="hit_rate_at_5",
        modalities=["audio", "text"],
        date=("2021-01-01", "2024-03-31"),
        domains=["Spoken"],
        task_subtypes=["Speech Transcription Retrieval"],
        license="cc-by-sa-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={"query": "Find the transcription of this spoken utterance."},
        is_beta=True,
    )


class WaxalT2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="WaxalT2ARetrieval",
        description=f"{_DESCRIPTION} Retrieve the recording matching a transcription.",
        reference="https://openreview.net/forum?id=DRVbx9ZqCB",
        dataset={
            "path": "vnahata/waxal-text-audio-retrieval",
            "revision": "6f1eb4e3c80d6c1b37143a7f17c98d1b4602f450",
        },
        type="Any2AnyRetrieval",
        category="t2a",
        eval_splits=["test"],
        eval_langs=_WAXAL_LANGS,
        main_score="hit_rate_at_5",
        modalities=["text", "audio"],
        date=("2021-01-01", "2024-03-31"),
        domains=["Spoken"],
        task_subtypes=["Speech Transcription Retrieval"],
        license="cc-by-sa-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={"query": "Find the recording of the following transcription."},
        is_beta=True,
    )

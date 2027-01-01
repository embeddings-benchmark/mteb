# 2M-Belebele listening comprehension in MTEB

`BelebeleAT2TReranking` turns the speech release of
[2M-Belebele](https://huggingface.co/datasets/facebook/2M-Belebele)
([paper](https://aclanthology.org/2025.findings-acl.569/), CC BY-SA 4.0) into
an audio + text to text reranking task. A query is the recording of one
FLORES-200 passage together with the written Belebele question in the same
language. The candidates are the four written answer options of that question
(`top_ranked`), and the correct one is the only relevant document. The main
score is accuracy at rank one, and chance is 25%.

All 73 languages of the speech release are included, with 65,371 queries on
35,535 passages and 856.73 hours of query audio. The Hub dataset
is `omkar334/BelebeleAT2TReranking`, with configurations
`<lang>-queries`, `<lang>-corpus`, `<lang>-qrels`, `<lang>-top_ranked` and one
`metadata` configuration.

## Selection rule

`create_data.py` reads the pinned source revision
`1355a3bf763d9b3d3862ad0ce7d157819576fbf4` and applies three checks.

1. The question is non-empty, the answer index is 1 to 4 and the four options
   are non-empty and distinct after case folding and normalizing whitespace.
2. Every sentence has at least one non-silent recording. We try takes in
   source order after resampling to 16 kHz and converting to 16-bit PCM.
   Silent Spanish FLEURS takes contain only -1, 0 and 1. We skip such takes
   and exclude the entire passage if any sentence has no usable take.
3. Within a passage, we keep the first valid occurrence of each question
   after the same case and whitespace normalization. Query IDs retain the
   original row numbers.

The selected takes are concatenated in sentence order and stored as 16-bit
mono FLAC (each file is decoded again and checked sample by sample). Speakers can
change between sentences. Questions about the same passage share its
recording. Spoken questions and answers are not used, and the passage text is
never part of a query. It is kept in the `metadata` configuration, with the
options, answer, duration and recording sources, for analysis only.

Candidate ids are content hashes of the option text and the candidate order is
a hash of the query and option ids, so neither carries the source answer
position.

## Spanish and Shona rebuild

The [original conversion](https://huggingface.co/datasets/omkar334/BelebeleAT2TReranking/tree/5107d2d1f5322c27b01246b76ad9ae4a845edb56)
took the first recording of each sentence and filtered questions independently.
We rebuilt Spanish and Shona from the same source and kept the other 71 subsets
unchanged.

In Spanish, 189 passages contained at least one silent sentence, including
four fully silent passages. Alternate takes restored 106 passages (201
queries). The other 83 passages (152 queries) had no usable alternative for
at least one sentence. In Shona, `sna_Latn-0440` and `sna_Latn-0441` have
the same passage and question but different options and answers. The
converter keeps `0440` with its original options and answer.

## Licence and sources

Each selected take is tagged in the source as either `fleurs`
([FLEURS](https://huggingface.co/datasets/google/fleurs), CC BY 4.0) or `meta`
(new 2M-Belebele recordings, CC BY-SA 4.0). No other source occurs. The text
comes from FLORES-200 and Belebele, both CC BY-SA 4.0. The conversion is
released under CC BY-SA 4.0 with this attribution in the dataset card.

## Build

```bash
python scripts/data/belebele_audio_qa/create_data.py --output-dir=build
python scripts/data/belebele_audio_qa/create_data.py --push --repo-id=<user>/BelebeleAT2TReranking --output-dir=build
```

Each language needs its 4 to 9 GB source Parquet file and one to two minutes of
CPU time. The build writes `_logs/<lang>/rows.jsonl` (status, drop reason or
number of fallback sentences), `metadata.jsonl` and `audit.json`.

To verify just the two affected subsets locally, use
`--languages=spa_Latn,sna_Latn` with a separate output directory. The
`--push` command generates the dataset card and metadata from the languages
in that directory, so a two-language build cannot replace the full dataset.

## Per language audit

Of the 65,700 source rows, 176 failed the original checks. We also excluded
152 Spanish questions with incomplete audio and one duplicate Shona question.
The correct answer is the single longest option in 21.7% of queries and
appears in the question in 56 of 65,371 queries. Passage recordings range
from 10.7 to 287 seconds.

| Subset | Queries | Passages | Audio hours | Median s | Max s | FLEURS takes | Meta takes |
|---|---|---|---|---|---|---|---|
| `afr_Latn` | 898 | 488 | 11.78 | 46.3 | 128.4 | 2116 | 1183 |
| `amh_Ethi` | 898 | 488 | 11.62 | 45.4 | 134.1 | 3164 | 135 |
| `arz_Arab` | 898 | 488 | 8.96 | 34.7 | 97.1 | 4 | 3295 |
| `asm_Beng` | 898 | 488 | 12.65 | 50.3 | 127.2 | 3208 | 91 |
| `azj_Latn` | 895 | 487 | 11.55 | 45.3 | 134.8 | 3138 | 146 |
| `ben_Beng` | 898 | 488 | 12.13 | 47.0 | 121.6 | 3252 | 47 |
| `bul_Cyrl` | 898 | 488 | 10.43 | 41.0 | 120.1 | 3272 | 27 |
| `cat_Latn` | 898 | 488 | 11.62 | 45.7 | 126.1 | 3014 | 285 |
| `ceb_Latn` | 898 | 488 | 12.79 | 49.2 | 132.5 | 3166 | 133 |
| `ces_Latn` | 898 | 488 | 10.38 | 40.7 | 118.1 | 3198 | 101 |
| `dan_Latn` | 898 | 488 | 10.43 | 41.3 | 119.3 | 3075 | 224 |
| `deu_Latn` | 898 | 488 | 10.71 | 41.1 | 119.1 | 3197 | 102 |
| `ell_Grek` | 898 | 488 | 10.48 | 40.7 | 123.8 | 3234 | 65 |
| `eng_Latn` | 898 | 488 | 9.52 | 37.1 | 112.2 | 3242 | 57 |
| `est_Latn` | 898 | 488 | 10.21 | 39.2 | 116.6 | 3125 | 174 |
| `fin_Latn` | 898 | 488 | 11.27 | 43.7 | 113.2 | 3218 | 81 |
| `fra_Latn` | 898 | 488 | 10.70 | 42.1 | 121.1 | 3234 | 65 |
| `guj_Gujr` | 898 | 488 | 9.72 | 37.7 | 112.1 | 3279 | 20 |
| `hau_Latn` | 897 | 488 | 14.93 | 57.0 | 147.5 | 3231 | 63 |
| `heb_Hebr` | 898 | 488 | 9.67 | 37.1 | 110.7 | 2872 | 427 |
| `hin_Deva` | 898 | 488 | 10.91 | 42.8 | 114.7 | 2813 | 486 |
| `hun_Latn` | 898 | 488 | 10.49 | 40.8 | 116.8 | 3278 | 21 |
| `hye_Armn` | 898 | 488 | 11.25 | 43.3 | 118.4 | 3260 | 39 |
| `ibo_Latn` | 894 | 488 | 16.42 | 63.6 | 150.7 | 3218 | 67 |
| `ind_Latn` | 898 | 488 | 11.88 | 45.7 | 135.5 | 3178 | 121 |
| `isl_Latn` | 897 | 488 | 10.22 | 39.1 | 106.3 | 1416 | 1881 |
| `ita_Latn` | 898 | 488 | 10.97 | 42.2 | 111.9 | 3250 | 49 |
| `jav_Latn` | 897 | 487 | 12.60 | 49.3 | 141.2 | 3227 | 70 |
| `jpn_Jpan` | 898 | 488 | 11.55 | 44.8 | 123.7 | 2930 | 369 |
| `kat_Geor` | 898 | 488 | 11.28 | 44.2 | 124.8 | 2579 | 720 |
| `kaz_Cyrl` | 896 | 488 | 12.92 | 50.1 | 141.8 | 3263 | 30 |
| `kea_Latn` | 898 | 488 | 13.22 | 51.6 | 151.6 | 3165 | 134 |
| `khk_Cyrl` | 898 | 488 | 12.00 | 46.7 | 193.7 | 3270 | 29 |
| `khm_Khmr` | 898 | 488 | 13.66 | 52.9 | 162.6 | 2714 | 585 |
| `kor_Hang` | 898 | 488 | 12.01 | 46.5 | 140.6 | 2859 | 440 |
| `lit_Latn` | 897 | 488 | 10.88 | 41.6 | 128.0 | 3229 | 65 |
| `lug_Latn` | 895 | 487 | 16.39 | 63.9 | 188.1 | 3066 | 223 |
| `luo_Latn` | 898 | 488 | 13.69 | 51.9 | 171.1 | 2761 | 538 |
| `lvs_Latn` | 898 | 488 | 10.97 | 42.7 | 126.9 | 2879 | 420 |
| `mal_Mlym` | 898 | 488 | 11.87 | 45.5 | 117.4 | 3200 | 99 |
| `mkd_Cyrl` | 897 | 488 | 10.40 | 40.6 | 110.3 | 3030 | 264 |
| `mya_Mymr` | 898 | 488 | 13.78 | 53.7 | 148.3 | 3261 | 38 |
| `nld_Latn` | 898 | 488 | 9.21 | 36.2 | 103.7 | 3017 | 282 |
| `nob_Latn` | 898 | 488 | 11.71 | 45.7 | 136.6 | 3066 | 233 |
| `npi_Deva` | 897 | 487 | 11.32 | 43.9 | 287.0 | 3273 | 24 |
| `ory_Orya` | 898 | 488 | 11.08 | 43.0 | 115.6 | 2167 | 1132 |
| `pan_Guru` | 898 | 488 | 11.50 | 44.5 | 140.2 | 2592 | 707 |
| `pbt_Arab` | 898 | 488 | 12.19 | 47.2 | 143.2 | 2970 | 329 |
| `pes_Arab` | 898 | 488 | 13.46 | 52.2 | 129.8 | 3018 | 281 |
| `pol_Latn` | 897 | 488 | 10.66 | 41.9 | 105.5 | 3143 | 154 |
| `por_Latn` | 898 | 488 | 12.23 | 47.3 | 144.9 | 3185 | 114 |
| `ron_Latn` | 898 | 488 | 11.31 | 44.5 | 123.6 | 3213 | 86 |
| `rus_Cyrl` | 898 | 488 | 10.76 | 41.3 | 128.4 | 3214 | 85 |
| `slk_Latn` | 898 | 488 | 10.37 | 40.6 | 116.3 | 2800 | 499 |
| `slv_Latn` | 898 | 488 | 10.31 | 39.1 | 122.3 | 3111 | 188 |
| `sna_Latn` | 896 | 487 | 13.94 | 53.8 | 148.9 | 3110 | 180 |
| `snd_Arab` | 893 | 487 | 11.69 | 46.0 | 142.1 | 3279 | 0 |
| `spa_Latn` | 746 | 405 | 8.89 | 41.6 | 99.0 | 2600 | 95 |
| `srp_Cyrl` | 898 | 488 | 12.15 | 46.8 | 121.9 | 3141 | 158 |
| `swe_Latn` | 898 | 488 | 11.49 | 44.6 | 134.4 | 3057 | 242 |
| `swh_Latn` | 898 | 488 | 14.57 | 55.9 | 170.6 | 3175 | 124 |
| `tam_Taml` | 898 | 488 | 12.39 | 48.1 | 144.5 | 3095 | 204 |
| `tel_Telu` | 897 | 488 | 11.91 | 46.7 | 140.3 | 2885 | 411 |
| `tgk_Cyrl` | 898 | 488 | 12.84 | 49.8 | 153.6 | 2985 | 314 |
| `tgl_Latn` | 898 | 488 | 14.52 | 55.9 | 151.3 | 2808 | 491 |
| `tha_Thai` | 898 | 488 | 11.34 | 42.8 | 115.0 | 3126 | 173 |
| `tur_Latn` | 898 | 488 | 11.32 | 44.2 | 127.6 | 3080 | 219 |
| `urd_Arab` | 897 | 488 | 11.06 | 43.7 | 124.3 | 2713 | 582 |
| `vie_Latn` | 898 | 488 | 10.64 | 40.7 | 109.5 | 3246 | 53 |
| `wol_Latn` | 898 | 488 | 13.59 | 52.4 | 151.9 | 2725 | 574 |
| `xho_Latn` | 898 | 488 | 12.74 | 49.4 | 150.4 | 3299 | 0 |
| `yor_Latn` | 895 | 488 | 14.39 | 55.1 | 166.4 | 3010 | 281 |
| `zho_Hans` | 898 | 488 | 10.25 | 40.1 | 115.6 | 3287 | 12 |

import wave

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Audio

import mteb


def test_belebele_ranks_original_choices_and_reuses_ordered_audio(
    tmp_path, monkeypatch
):
    task = mteb.get_task("BelebeleAT2TReranking", hf_subsets=["eng_Latn"])
    from mteb.tasks.reranking.multilingual._belebele_audio_data import convert_subset

    first = {"audio": {"sampling_rate": 8000, "wav": [0.2] * 8000}}
    second = {"audio": {"sampling_rate": 16000, "wav": [-0.4] * 16000}}
    alternate = {"audio": {"sampling_rate": 16000, "wav": [0.7] * 16000}}
    passage = {
        "flores_passage": "A first sentence. A second sentence.",
        "flores_sentences": ["A first sentence.", "A second sentence."],
        "audio_segments": [[first, alternate], [second]],
        "mc_answer1": "12",
        "mc_answer2": "26",
        "mc_answer3": "40",
        "mc_answer4": "70",
        "question_audio": [alternate],
        "answer_1_audio": [alternate],
    }
    source = tmp_path / "test.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {**passage, "question": "How many?", "correct_answer_num": "2"},
                {
                    **passage,
                    "question": "Which number?",
                    "correct_answer_num": "1",
                    "mc_answer2": " 12 ",
                },
                {
                    **passage,
                    "question": "What is the limit?",
                    "correct_answer_num": "4",
                },
            ]
        ),
        source,
    )
    cache = tmp_path / "converted"
    monkeypatch.setenv("MTEB_BELEBELE_AUDIO_DATA", str(cache))
    output = cache / "eng_Latn"
    output.mkdir(parents=True)
    audit = convert_subset(pq.ParquetFile(source), "eng_Latn", output)
    assert audit["source_rows"] == 3
    assert audit["duplicate_choice_rows"] == [1]
    assert audit["num_passages"] == 1

    task.load_data()
    split = task.dataset["eng_Latn"]["test"]
    queries = split["queries"].cast_column("audio", Audio(decode=False))
    assert set(queries.column_names) == {"id", "audio", "text"}
    assert list(queries["text"]) == ["How many?", "What is the limit?"]
    assert len({row["audio"]["path"] for row in queries}) == 1
    corpus = dict(zip(split["corpus"]["id"], split["corpus"]["text"], strict=True))
    for query, gold_answer in zip(queries, ["26", "70"], strict=True):
        candidates = split["top_ranked"][query["id"]]
        assert [corpus[candidate] for candidate in candidates] == [
            "12",
            "26",
            "40",
            "70",
        ]
        assert split["relevant_docs"][query["id"]] == {
            next(
                candidate
                for candidate in candidates
                if corpus[candidate] == gold_answer
            ): 1
        }

    with wave.open(queries[0]["audio"]["path"], "rb") as wav:
        assert wav.getframerate() == 16000
        assert wav.getnframes() == 32000
        audio = np.frombuffer(wav.readframes(32000), dtype="<i2") / 32768
    np.testing.assert_allclose(audio[8000], 0.2, atol=0.001)
    np.testing.assert_allclose(audio[24000], -0.4, atol=0.001)

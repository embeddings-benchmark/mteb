"""Audit the pins against the official HumMusQA release and export provenance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import pyarrow.parquet as pq
from torchcodec.decoders import AudioDecoder

from mteb.tasks.reranking.eng.hummus_qa import (
    _EXCLUDED_QUESTION,
    _OPTION_COLUMNS,
    HumMusQAAT2TReranking,
    _has_open_recording_license,
    _query_id,
    _validate_options,
)

ZENODO = "https://zenodo.org/records/18462524"
ZENODO_MD5 = {
    "HumMusQA.csv": "a5c00b4d5135d403a6c0e22c8be7808c",
    "metadata.csv": "55b6d6ac5437b05a727301e5bed48d16",
    "audio_excerpts.zip": "ddc558760480cf6048f300c1a91184f4",
}
ANNOTATION_LICENSE = "https://creativecommons.org/licenses/by/4.0/"
HUB_REVISION = HumMusQAAT2TReranking.metadata.dataset["revision"]
JAMENDO_TRACK = re.compile(r"https://www\.jamendo\.com/track/(\d+)")
QUESTION_FIELDS = {
    "Song link": "song_link",
    "start time": "excerpt_start_time",
    "end time": "excerpt_end_time",
    "Question": "question",
    "True answer": "answer",
    "Distractor 1": "distractor_1",
    "Distractor 2": "distractor_2",
    "Distractor 3": "distractor_3",
    "Main Category": "main_category",
    "Secondary Categories": "secondary_categories",
    "Difficulty": "difficulty",
}
RECORDING_FIELDS = {
    "track_id": "jamendo_id",
    "song_link": "song_link",
    "name": "song_name",
    "artist_name": "artist_name",
    "album_name": "album_name",
    "license_ccurl": "song_license_url",
}
HUB_STRINGIFIED_BLANKS = {"Distractor 1", "Distractor 3", "album_name"}
MISSING_DISTRACTOR = (
    "Zenodo Distractor 3 is blank. Hub distractor_3 is the string 'nan'"
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def _write_csv(path: Path, rows: list[dict[str, str | int | float]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _file_hash(path: Path, algorithm: str) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, algorithm).hexdigest()


def _track_id(url: str) -> str:
    match = JAMENDO_TRACK.fullmatch(url)
    if match is None:
        raise ValueError(f"Invalid Jamendo source URL: {url}")
    return match[1]


def _seconds(time: str) -> int:
    minutes, seconds = map(int, time.split(":"))
    if not 0 <= seconds < 60 or minutes < 0:
        raise ValueError(f"Invalid excerpt timestamp: {time}")
    return minutes * 60 + seconds


def _compare_fields(
    source_id: str,
    official: dict[str, str],
    hub: dict[str, str],
    fields: dict[str, str],
) -> None:
    for field, hub_field in fields.items():
        expected = official[field]
        actual = hub[hub_field]
        if expected == actual:
            continue
        if field in HUB_STRINGIFIED_BLANKS and expected == "" and actual == "nan":
            continue
        raise ValueError(f"{source_id}: {field} differs between Zenodo and the Hub")


def _audit_audio(
    clip: bytes, expected_seconds: int, source_id: str
) -> dict[str, int | float]:
    samples = AudioDecoder(clip).get_all_samples()
    sample_count = samples.data.shape[-1]
    duration = sample_count / samples.sample_rate
    # The MP3 for q38_337998 is about 60 ms shorter than its nominal 60-second window.
    if abs(duration - expected_seconds) > 0.1:
        raise ValueError(
            f"{source_id}: decoded {duration:.6f}s, expected {expected_seconds}s"
        )
    return {
        "window_seconds": expected_seconds,
        "decoded_seconds": duration,
        "decoded_samples": sample_count,
        "sample_rate_hz": samples.sample_rate,
    }


def audit(source_dir: Path, hub_parquet: Path, output_dir: Path) -> None:
    """Validate source data and write per-question and per-recording audit records."""
    for filename, expected in ZENODO_MD5.items():
        actual = _file_hash(source_dir / filename, "md5")
        if actual != expected:
            raise ValueError(f"Unexpected MD5 for {filename}: {actual}")

    questions = _read_csv(source_dir / "HumMusQA.csv")
    recordings = _read_csv(source_dir / "metadata.csv")
    manifest = {_track_id(track["song_link"]): track for track in recordings}
    if len(recordings) != 108 or len(manifest) != len(recordings):
        raise ValueError("Unexpected recording count or duplicate Jamendo ID")
    if any(track_id != track["track_id"] for track_id, track in manifest.items()):
        raise ValueError("Manifest track ID differs from the validated Jamendo URL")

    hub = pq.ParquetFile(hub_parquet)
    if len(questions) != 320 or hub.metadata.num_rows != len(questions):
        raise ValueError("Expected 320 questions in both releases")
    hub_rows = (
        row for batch in hub.iter_batches(batch_size=8) for row in batch.to_pylist()
    )

    included = []
    excluded = []
    eligible = Counter()
    used_tracks = set()
    window_hashes: dict[tuple[str, int, int], str] = {}
    archive_names = set()

    with ZipFile(source_dir / "audio_excerpts.zip") as archive:
        for number, (question, row) in enumerate(
            zip(questions, hub_rows, strict=True), 1
        ):
            track_id = _track_id(question["Song link"])
            track = manifest[track_id]
            source_id = f"q{number}_{track_id}"
            if (
                track["song_link"] != question["Song link"]
                or source_id != row["identifier"]
            ):
                raise ValueError(f"{source_id}: unexpected URL or question identifier")
            _compare_fields(source_id, question, row, QUESTION_FIELDS)
            _compare_fields(source_id, track, row, RECORDING_FIELDS)

            filename = f"{source_id}.mp3"
            archive_name = f"audio_excerpts/{filename}"
            archive_names.add(archive_name)
            start = _seconds(question["start time"])
            end = _seconds(question["end time"])
            license_url = track["license_ccurl"]
            provenance = {
                "source_id": source_id,
                "query_id": _query_id(source_id),
                "jamendo_id": track_id,
                "track_url": track["song_link"],
                "title": track["name"],
                "artist": track["artist_name"],
                "license_url": license_url,
                "excerpt_start": question["start time"],
                "excerpt_end": question["end time"],
                "released_file": archive_name,
                "zenodo_record": ZENODO,
                "hub_revision": HUB_REVISION,
            }
            if not _has_open_recording_license(license_url):
                excluded.append(
                    provenance
                    | {"reason": "Recording license is outside CC BY and CC BY-SA"}
                )
                continue

            eligible[license_url] += 1
            clip = archive.read(archive_name)
            if row["audio"]["path"] != filename or row["audio"]["bytes"] != clip:
                raise ValueError(
                    f"{source_id}: Hub audio differs from the released excerpt"
                )

            if source_id == _EXCLUDED_QUESTION:
                if question["Distractor 3"] != "" or row["distractor_3"] != "nan":
                    raise ValueError(
                        f"{source_id}: expected the known missing distractor"
                    )
                excluded.append(provenance | {"reason": MISSING_DISTRACTOR})
                continue

            _validate_options(source_id, [row[column] for column in _OPTION_COLUMNS])
            audio_sha256 = hashlib.sha256(clip).hexdigest()
            window = (track_id, start, end)
            if window_hashes.setdefault(window, audio_sha256) != audio_sha256:
                raise ValueError(
                    f"{source_id}: recordings for this excerpt window differ"
                )
            used_tracks.add(track_id)
            included.append(
                provenance
                | _audit_audio(clip, end - start, source_id)
                | {"audio_sha256": audio_sha256}
            )

        if {
            entry.filename for entry in archive.infolist() if not entry.is_dir()
        } != archive_names:
            raise ValueError(
                "The archive members do not exactly match the 320 source IDs"
            )

    retained_counts = len(included), len(window_hashes), len(used_tracks)
    if sum(eligible.values()) != 83 or retained_counts != (82, 59, 28):
        raise ValueError(
            f"Unexpected licensed or retained counts: {eligible}, {retained_counts}"
        )
    if len(set(window_hashes.values())) != len(window_hashes):
        raise ValueError("Distinct excerpt windows unexpectedly share identical audio")
    if sum(row["reason"] == MISSING_DISTRACTOR for row in excluded) != 1:
        raise ValueError(
            "Expected one missing-distractor exclusion in the licensed subset"
        )

    attribution = []
    for track_id in sorted(used_tracks, key=int):
        track = manifest[track_id]
        attribution.append(
            {
                "jamendo_id": track_id,
                "track_url": track["song_link"],
                "title": track["name"],
                "artist": track["artist_name"],
                "album": track["album_name"],
                "license_url": track["license_ccurl"],
                "attribution": (
                    f"{track['name']} by {track['artist_name']}, {track['song_link']}; "
                    f"{track['license_ccurl']}. Excerpts released by the HumMusQA authors."
                ),
                "zenodo_record": ZENODO,
                "hub_revision": HUB_REVISION,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "excerpts.csv", included)
    _write_csv(output_dir / "exclusions.csv", excluded)
    _write_csv(output_dir / "attribution.csv", attribution)
    durations = [float(row["decoded_seconds"]) for row in included]
    summary = {
        "zenodo_record": ZENODO,
        "zenodo_file_md5": ZENODO_MD5,
        "hub_revision": HUB_REVISION,
        "hub_parquet_sha256": _file_hash(hub_parquet, "sha256"),
        "annotation_license": ANNOTATION_LICENSE,
        "questions_joined": len(questions),
        "recordings_in_manifest": len(recordings),
        "license_eligible_questions": sum(eligible.values()),
        "license_eligible_by_url": dict(sorted(eligible.items())),
        "excluded_by_reason": dict(Counter(row["reason"] for row in excluded)),
        "retained_questions": len(included),
        "retained_windows": len(window_hashes),
        "retained_recordings": len(used_tracks),
        "retained_questions_by_license": dict(
            sorted(Counter(row["license_url"] for row in included).items())
        ),
        "decoded_seconds": {
            "min": min(durations),
            "median": statistics.median(durations),
            "mean": statistics.mean(durations),
            "max": max(durations),
            "total": sum(durations),
        },
        "decoded_duration_exceptions": [
            row["source_id"]
            for row in included
            if row["decoded_seconds"] != row["window_seconds"]
        ],
    }
    summary_json = json.dumps(summary, indent=2, ensure_ascii=False)
    (output_dir / "audit.json").write_text(summary_json + "\n", encoding="utf-8")
    print(summary_json)


def main() -> None:
    """Run the audit from the repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("hub_parquet", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    audit(args.source_dir, args.hub_parquet, args.output_dir)


if __name__ == "__main__":
    main()

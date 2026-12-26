import struct
from collections import Counter

from datasets import Audio, DatasetDict, load_dataset

from mteb._content_hashes import hash_audio, hash_image

SOURCE = "mteb/TaxaBench-8k-classification"
OUTPUT = "TaxaBench-2k-classification"
HF_REPO = "mteb/TaxaBench-2k-classification"
TARGET_SIZE = 2_000
KNOWN_BAD_WAVS = {
    ("Pandion haliaetus", 3_317_804): 3_317_716,
    ("Quiscalus quiscula", 2_678_828): 2_678_740,
}


def repair_known_wav(row):
    audio = row["audio"]
    audio_bytes = audio.get("bytes")
    file_size = len(audio_bytes) if audio_bytes is not None else 0
    expected_data_size = KNOWN_BAD_WAVS.get((row["label"], file_size))

    if expected_data_size is None:
        return {"audio": audio, "audio_header_repaired": False}
    if audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
        raise ValueError(f"Expected WAV data for {row['label']} ({file_size} bytes).")
    if audio_bytes[36:40] != b"data":
        raise ValueError("Expected a standard WAV data chunk at offset 36.")

    riff_size = struct.unpack_from("<I", audio_bytes, 4)[0]
    data_size = struct.unpack_from("<I", audio_bytes, 40)[0]
    if data_size != expected_data_size or riff_size != file_size - 52:
        raise ValueError(
            f"Unexpected WAV header for {row['label']} ({file_size} bytes): "
            f"RIFF size {riff_size}, data size {data_size}."
        )

    repaired = bytearray(audio_bytes)
    struct.pack_into("<I", repaired, 4, file_size - 8)
    struct.pack_into("<I", repaired, 40, file_size - 44)
    return {
        "audio": {"path": audio.get("path"), "bytes": bytes(repaired)},
        "audio_header_repaired": True,
    }


# Load dataset
ds = load_dataset(SOURCE, split="test")
ds = ds.cast_column("audio", Audio(decode=False))
ds = ds.map(repair_known_wav, desc="Repairing known malformed WAV headers")
repair_count = sum(ds["audio_header_repaired"])
if repair_count != len(KNOWN_BAD_WAVS):
    raise RuntimeError(
        f"Expected to repair {len(KNOWN_BAD_WAVS)} known WAV files, "
        f"but repaired {repair_count}."
    )
print(f"Repaired malformed WAV headers: {repair_count}")
ds = ds.remove_columns("audio_header_repaired")
ds = ds.cast_column("audio", Audio())

# Remove duplicate images before class selection so duplicates cannot be split
# across train and validation folds during cross-validation.
seen_images = set()
unique_image_indices = []
for index, image in enumerate(ds["image"]):
    image_hash = hash_image(image)
    if image_hash not in seen_images:
        seen_images.add(image_hash)
        unique_image_indices.append(index)

image_duplicates_removed = len(ds) - len(unique_image_indices)
ds = ds.select(unique_image_indices)
print(f"Duplicate images removed: {image_duplicates_removed}")

# Select the most frequent classes until reaching the target size. Include all
# classes tied with the class count at the cutoff.
class_counts = Counter(ds["label"])
ranked_classes = sorted(class_counts.items(), key=lambda item: (-item[1], item[0]))
selected_classes = set()
selected_count = 0
cutoff_count = None

for label, count in ranked_classes:
    selected_classes.add(label)
    selected_count += count
    if selected_count >= TARGET_SIZE:
        cutoff_count = count
        break

if cutoff_count is None:
    raise SystemExit("The source dataset is empty.")

selected_classes.update(
    label for label, count in ranked_classes if count == cutoff_count
)
selected_indices = [
    index for index, label in enumerate(ds["label"]) if label in selected_classes
]
subset = ds.select(selected_indices)

# Also remove repeated audio clips among the selected classes to prevent audio
# leakage between cross-validation folds.
seen_audios = set()
unique_audio_indices = []
for index in range(len(subset)):
    audio_hash = hash_audio(subset[index]["audio"])
    if audio_hash not in seen_audios:
        seen_audios.add(audio_hash)
        unique_audio_indices.append(index)

audio_duplicates_removed = len(subset) - len(unique_audio_indices)
subset = subset.select(unique_audio_indices)

print(f"Duplicate audio clips removed: {audio_duplicates_removed}")
print(f"Selected classes: {len(set(subset['label']))}")
print(f"Cutoff: {cutoff_count} examples per class")
final_counts = Counter(subset["label"])
print(
    f"Final class count range: {min(final_counts.values())}-"
    f"{max(final_counts.values())}"
)
print(f"Total examples: {len(subset)} (target: {TARGET_SIZE})")

# Save locally
subset.save_to_disk(OUTPUT)

# Upload to Hugging Face
DatasetDict({"test": subset}).push_to_hub(HF_REPO, private=False)

print(f"\nUploaded: https://huggingface.co/datasets/{HF_REPO}")

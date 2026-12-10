from collections import Counter

from datasets import DatasetDict, load_dataset

SOURCE = "mteb/TaxaBench-8k-classification"
OUTPUT = "TaxaBench-2k-classification"
HF_REPO = "mteb/TaxaBench-2k-classification"
TARGET_SIZE = 2_000

# Load dataset
ds = load_dataset(SOURCE, split="test")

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

print(f"Selected classes: {len(selected_classes)}")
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

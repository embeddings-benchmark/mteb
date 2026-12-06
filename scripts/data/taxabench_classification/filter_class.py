from collections import Counter
import random

from datasets import load_dataset, DatasetDict

SOURCE = "mteb/TaxaBench-8k-classification"
OUTPUT = "TaxaBench-37"
HF_REPO = "mteb/TaxaBench-37"

MIN_SAMPLES = 20
SEED = 42

# Load original dataset
ds = load_dataset(SOURCE, split="test")

# Select species with at least 20 examples
counts = Counter(ds["label"])

selected_species = sorted(
    species
    for species, count in counts.items()
    if count >= MIN_SAMPLES
)

print(f"Selected species: {len(selected_species)}")

# Sample 20 examples per species
rng = random.Random(SEED)
selected_indices = []

for species in selected_species:
    indices = [
        i for i, label in enumerate(ds["label"])
        if label == species
    ]

    selected_indices.extend(
        rng.sample(indices, MIN_SAMPLES)
    )

# Shuffle dataset
rng.shuffle(selected_indices)

# Create balanced subset
subset = ds.select(selected_indices)

# Save locally
subset.save_to_disk(OUTPUT)
print(f"Saved locally to: {OUTPUT}")

# Prepare Hugging Face dataset
dataset = DatasetDict({"test": subset})

# Upload to Hugging Face
dataset.push_to_hub(
    HF_REPO,
    private=False
)

# Summary
print("\nDataset successfully created!")
print(f"Repository: https://huggingface.co/datasets/{HF_REPO}")
print(f"Species: {len(selected_species)}")
print(f"Examples: {len(subset)}")
print(f"Samples per species: {MIN_SAMPLES}")

print("\nClass distribution:")
for species, count in Counter(subset["label"]).most_common():
    print(f"{count:3d}  {species}")

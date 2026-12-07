from collections import defaultdict, Counter
import random

from datasets import load_dataset, DatasetDict

SOURCE = "mteb/TaxaBench-8k-classification"
OUTPUT = "TaxaBench-37"
HF_REPO = "mteb/TaxaBench-37"

MIN_SAMPLES = 20
SEED = 42

# Load dataset
ds = load_dataset(SOURCE, split="test")

# Deduplicate images
seen_images = set()
unique_indices = []

for i, image in enumerate(ds["image"]):
    image_hash = hash(image.tobytes())

    if image_hash not in seen_images:
        seen_images.add(image_hash)
        unique_indices.append(i)

ds = ds.select(unique_indices)

print(f"Examples after image deduplication: {len(ds)}")

# Group examples by species
species_indices = defaultdict(list)

for i, label in enumerate(ds["label"]):
    species_indices[label].append(i)

# Keep species with enough unique images
selected_species = sorted(
    species
    for species, indices in species_indices.items()
    if len(indices) >= MIN_SAMPLES
)

print(f"Selected species: {len(selected_species)}")

# Sample balanced subset
rng = random.Random(SEED)
selected_indices = []

for species in selected_species:
    indices = species_indices[species]
    selected_indices.extend(
        rng.sample(indices, MIN_SAMPLES)
    )

rng.shuffle(selected_indices)

subset = ds.select(selected_indices)

# Final validation
print("\nFinal class distribution:")
for species, count in Counter(subset["label"]).most_common():
    print(f"{count:3d} {species}")

print(f"\nTotal examples: {len(subset)}")

# Save locally
subset.save_to_disk(OUTPUT)

# Upload to Hugging Face
DatasetDict({"test": subset}).push_to_hub(
    HF_REPO,
    private=False
)

print(f"\nUploaded: https://huggingface.co/datasets/{HF_REPO}")

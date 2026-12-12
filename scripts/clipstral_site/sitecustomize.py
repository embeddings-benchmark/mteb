"""Loaded by Python at startup (the slurm script puts this folder on PYTHONPATH), including in DataLoader workers.

MemotionT2IRetrieval has one truncated image in its corpus (corpus-train-4576); PIL raises "image file is truncated"
and the whole task fails. Let PIL load what is there (the missing bottom of the image is padded) for this run only.
"""

from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

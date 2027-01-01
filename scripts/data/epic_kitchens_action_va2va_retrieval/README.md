# EPICKitchensActionVA2VARetrieval

`create_data.py` builds [`mteb/EPICKitchensActionVA2VARetrieval`](https://huggingface.co/datasets/mteb/EPICKitchensActionVA2VARetrieval)
from the EPIC-KITCHENS-100 annotations and the `lightly-ai/epic-kitchens-100-clips` mirror (both pinned in the
script). It needs `ffmpeg` with libx264.

Selection, from the 37,455 actions of the 18 participants in the EPIC-KITCHENS-100 extension videos (all train split):

- 1.5–8 s long (drops 20,612 shorter and 2,073 longer actions): shorter segments carry little sound or motion,
  longer ones often contain several actions.
- at most half covered by an action of another class (14,770 → 13,664): the clip should show its own action.
- query participants: a seeded draw (seed 0) of 6 of the 13 participants with at least 1,000 actions, so each can give
  queries for many classes: P01, P06, P22, P25, P26, P35. Documents come from the other 12, so no query shares a
  kitchen with a document.
- a class is kept if it has queries from ≥2 and documents from ≥4 participants, so it is not matched through one
  kitchen (6,866 actions, 128 classes).
- at most 3 queries and 5 documents per class and participant, spread over the participant's videos, so one
  participant cannot dominate a class: 1,195 queries, 2,605 documents.

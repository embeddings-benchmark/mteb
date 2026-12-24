You are reviewing files for a retrieval dataset: photo of a species ↔ field video of the same species.
Each sheet shows several items with an id. Look at every sheet image and judge every item from the pictures only.
Do not open any other file; in particular do not look for earlier decisions. Judge each item yourself; no scripts or other models.

Video items (V…): 8 frames of one video, in order. Photo items (P…): one photo. The species name and its family, order and class are printed with the item.
Write for each item:
- decision: `remove` if any reason below applies, otherwise `keep`
- code: the first reason that applies, or `ok`
  - `text`: readable text in the picture names the organism (common or scientific name)
  - `not_real`: drawing, animation, render, map, title card, microscope image or laboratory footage
  - `dead`: only a dead or museum specimen, shell, egg, track, statue or toy
  - `people`: people, not the organism, are the main subject
  - `absent`: the organism cannot be seen at all
  - `wrong`: clearly a different kind of organism than the label
- hard: `yes` if the organism is small, far away or partly hidden but can still be seen (this is NOT a reason to remove)
- note: one short sentence on what is shown

Pair items (D…): two files, A and B (a photo, or 4 frames of a video).
- decision: `remove` if both come from the same photograph or the same recording (crop, copy, re-encoding, other moment of the same shot), otherwise `keep`
- code: `same` or `ok`; hard: empty; note: one short sentence comparing them

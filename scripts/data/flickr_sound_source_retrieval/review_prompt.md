You are checking files for a retrieval dataset: photo of a sound source ↔ home video in which that source is heard.
Each sheet shows several items with an id. Look at every sheet and judge every item from the pictures and the printed text only.
Judge each item yourself; no scripts or other models. Do not look for earlier decisions.

Video items (V…): 8 frames of one clip, in order, with the source that is said to be heard and the uploader's text. You cannot hear the sound.
- `remove` if any reason below applies, otherwise `keep`
- code: the first reason that applies, or `ok`
  - `not_real`: the pictures or the text show that the sound comes from a toy, model, game, film, TV, radio or phone
  - `wrong`: the pictures or the text show that another kind of source makes the sound
  - `child`: the face of a child can be recognised
- A source that cannot be seen is NOT a reason to remove.

Photo items (P…): one photo, with the name of its source.
- `remove` if any reason below applies, otherwise `keep`
- code: the first reason that applies, or `ok`
  - `wrong`: another kind of thing than the name (a tram for "train", a wasp for "bee"), or a wild relative of a named domestic animal
  - `silent`: a thing that makes no sound of its own as shown (still water for "stream or waterfall")
  - `unclear`: too small, cut off or blurred to recognise
  - `edited`: collage, drawing, pasted graphics, or text on the photo
  - `child`: the face of a child can be recognised

Write one CSV row per item: id, decision, code, note (one short sentence on what is shown).

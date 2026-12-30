Each sheet shows up to 4 items, one per row, with an id. A row has the title of a Wikipedia article, the caption of a video in that article, the lead photo of the article (left) and 4 frames of the video (right), in order.
The task of the dataset: find the video from the photo and the caption together. Judge every item from the sheet only. Do not open any other file; do not look for earlier decisions. No scripts or other models for judging.

Write for each item:
- video: `ok` if it is camera footage (also old, black-and-white, night, satellite or microscope footage, films and TV recordings), otherwise `not_footage` (animation, computer graphics, data visualisation, slideshow of stills, screen recording)
- photo: `ok` if it is a photograph, otherwise `not_photo` (drawing, painting, map, diagram, logo, text scan, render, screenshot)
- same_moment: `yes` if the photo is a frame of the video or was clearly taken at the same event at the same moment (same people, clothes, objects and place), otherwise `no`
- match: `yes` if the video can plausibly show what the caption says, `no` if it clearly shows something else
- note: one short sentence on photo and video

`missing` if a photo or video is not shown on the sheet.

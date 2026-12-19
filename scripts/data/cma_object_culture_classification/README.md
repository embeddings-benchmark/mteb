# CMAObjectCultureImageTextClassification

`create_data.py` builds [`mteb/CMAObjectCultureImageTextClassification`](https://huggingface.co/datasets/mteb/CMAObjectCultureImageTextClassification)
from the [Cleveland Museum of Art Open Access API](https://openaccess-api.clevelandart.org/) (CC0).

Rows, from the API pages fetched on 2026-12-17:
- 12,635 candidate objects (listed object types, one culture string that maps to one of the 15 regions, with title,
  technique and image);
- 6,660 after the caps of 5 objects per title and region and 600 per region;
- 5,520 after dropping 1,101 repeated texts, 12 repeated images and 27 attributions that name a second country
  (train 3,725 / test 1,795).

The collection changes over time, so a later run can select slightly different objects.

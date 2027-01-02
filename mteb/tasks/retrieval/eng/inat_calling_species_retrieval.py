from __future__ import annotations

from typing import Any

from datasets import Dataset, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

# English common names from the iNaturalist taxa API (2026-12-30), None where iNaturalist gives none
_COMMON_NAMES = {
    "Acris blanchardi": "Blanchard's Cricket Frog",
    "Aleeta curvicosta": "Floury Baker",
    "Alytes obstetricans": "Common Midwife Toad",
    "Amphipsalta zelandica": "Chorus Cicada",
    "Anaxyrus americanus": "American Toad",
    "Anaxyrus fowleri": "Fowler's Toad",
    "Anaxyrus terrestris": "Southern Toad",
    "Bombina bombina": "European Fire-Bellied Toad",
    "Bufo bufo": "European Toad",
    "Bufotes viridis": "Green Toad",
    "Chorthippus biguttulus": "Bow-winged Grasshopper",
    "Chorthippus brunneus": "Common Field Grasshopper",
    "Chorthippus dorsatus": "Steppe Grasshopper",
    "Chorthippus mollis": "Lesser Grasshopper",
    "Cicada barbara": None,
    "Cicada orni": "Ash Cicada",
    "Conocephalus brevipennis": "Short-winged Meadow Katydid",
    "Crinia signifera": "Common Eastern Froglet",
    "Cryptotympana atrata": "Eastern horse cicada",
    "Dryophytes chrysoscelis": "Cope's Gray Tree Frog",
    "Dryophytes cinereus": "American Green Tree Frog",
    "Dryophytes versicolor": "Gray Treefrog",
    "Duttaphrynus melanostictus": "Asian Common Toad",
    "Eleutherodactylus coqui": "Common Coqui",
    "Engystomops pustulosus": "Túngara Frog",
    "Eumodicogryllus bordigalensis": "Verge Cricket",
    "Graptopsaltria nigrofuscata": "Large Brown Cicada",
    "Gryllodes sigillatus": "Tropical House Cricket",
    "Gryllus bimaculatus": "Southern Field Cricket",
    "Gryllus campestris": "European Field Cricket",
    "Gryllus pennsylvanicus": "Fall Field Cricket",
    "Henicopsaltria eydouxii": "Razor Grinder",
    "Hyalessa maculaticollis": "Robust Cicada",
    "Hyla arborea": "European Tree Frog",
    "Incilius nebulifer": "Gulf Coast Toad",
    "Limnodynastes peronii": "Striped Marsh Frog",
    "Lithobates catesbeianus": "American Bullfrog",
    "Lithobates clamitans": "North American Green Frog",
    "Lithobates pipiens": "Northern Leopard Frog",
    "Lithobates sphenocephalus": "Southern Leopard Frog",
    "Lithobates sylvaticus": "Wood Frog",
    "Lyristes plebejus": "Common Cicada",
    "Magicicada cassinii": "Cassin's 17-year Cicada",
    "Magicicada septendecim": "Pharaoh Cicada",
    "Magicicada tredecassini": "Cassin's 13-Year Cicada",
    "Microcentrum rhombifolium": "Greater Anglewing",
    "Neoconocephalus ensiger": "Sword-bearing Conehead",
    "Neoconocephalus nebrascensis": "Nebraska Conehead",
    "Neoconocephalus retusus": "Round-tipped Conehead",
    "Neotibicen pruinosus": "Scissor Grinder",
    "Neotibicen tibicen": "Swamp Cicada",
    "Oecanthus dulcisonans": "Large Tree-cricket",
    "Oecanthus fultoni": "Snowy Tree Cricket",
    "Oecanthus pellucens": "Italian Tree Cricket",
    "Oecanthus quadripunctatus": "Four-spotted Tree Cricket",
    "Orchelimum nigripes": "Black-legged Meadow Katydid",
    "Orchelimum pulchellum": "Handsome Meadow Katydid",
    "Orchelimum silvaticum": "Long-spurred Meadow Katydid",
    "Pelodryas caerulea": "Australian Green Tree Frog",
    "Pelophylax perezi": "Iberian Green Frog",
    "Pelophylax ridibundus": "Marsh Frog",
    "Psaltoda moerens": "Redeye Cicada",
    "Psaltoda plaga": "Black Prince",
    "Pseudacris crucifer": "Spring Peeper",
    "Pseudacris regilla": "Pacific chorus frog",
    "Pseudochorthippus parallelus": "Meadow Grasshopper",
    "Quesada gigas": "Giant Cicada",
    "Rana temporaria": "European Common Frog",
    "Roeseliana roeselii": "Roesel's Bush-cricket",
    "Sinfonia opalifera": "Priest Cicada",
    "Tettigettalna argentata": None,
    "Tettigonia cantans": "Upland Green Bush-cricket",
    "Tettigonia viridissima": "Great Green Bush-cricket",
    "Tibicinoides vanduzeei": "Van Duzee's Cicada",
    "Yoyetta celis": "Silver Princess",
}


class INatCallingSpeciesIA2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="INatCallingSpeciesIA2TRetrieval",
        description=(
            "Name the species of a calling animal from a photo and a sound recording of the same iNaturalist "
            "observation. The documents are the common and scientific names of 75 species of frogs, toads, crickets, "
            "katydids, grasshoppers and cicadas."
        ),
        reference="https://www.inaturalist.org",
        dataset={
            "path": "mteb/INatCallingSpeciesImageAudioClassification",
            "revision": "7fe1cf45cf337c62e00d9c440cc23b1ec24443a7",
        },
        type="Any2AnyRetrieval",
        category="ia2t",
        modalities=["image", "audio", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2005-04-30", "2026-12-06"),
        domains=["Bioacoustics", "Nature"],
        task_subtypes=["Species Classification"],
        # Each photo and sound keeps its iNaturalist licence, listed per item on the Hub.
        # Photos: CC BY-NC 4.0 792, CC BY 4.0 164, CC0 27. Sounds: CC BY-NC 4.0 800, CC BY 4.0 158, CC0 25.
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        prompt={
            "query": "Identify the animal species from the photo and the sound recording of the same observation."
        },
        adapted_from=["INatCallingSpeciesImageAudioClassification"],
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = load_dataset(**self.metadata.dataset, num_proc=num_proc)
        self.dataset_transform(num_proc=num_proc)
        self.data_loaded = True

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        rows = self.dataset["test"]
        doc_ids = {name: f"d{i}" for i, name in enumerate(_COMMON_NAMES)}
        query_ids = [f"q{i}" for i in range(len(rows))]
        corpus = Dataset.from_dict(
            {
                "id": list(doc_ids.values()),
                "text": [
                    f"{common} ({name})" if common else name
                    for name, common in _COMMON_NAMES.items()
                ],
            }
        )
        self.dataset = {
            "default": {
                "test": {
                    "corpus": corpus,
                    "queries": rows.select_columns(["image", "audio"]).add_column(
                        "id", query_ids
                    ),
                    "relevant_docs": {
                        query: {doc_ids[name]: 1}
                        for query, name in zip(query_ids, rows["label"], strict=True)
                    },
                    "top_ranked": None,
                }
            }
        }

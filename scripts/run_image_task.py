"""Run one Cinematic(image) task on one image-text model; shim for mteb's EVA-CLIP loader.

  python run_image_task.py -m laion/CLIP-ViT-H-14-laion2B-s32B-b79K -t FilmShotScaleProbe -o RESULTS_DIR --batch-size 32
  python run_image_task.py -m QuanSun/EVA02-CLIP-bigE-14 --check        # build the model and encode one text, no task

Why a shim: mteb's evaclip_loader passes the registry name ("QuanSun/EVA02-CLIP-bigE-14") to eva_clip, which turns "/" into "-"
and then finds no model config called "QuanSun-EVA02-CLIP-bigE-14" (its configs are named "EVA02-CLIP-bigE-14"). The shim
wraps eva_clip's create_model_and_transforms and get_tokenizer to drop the "QuanSun/" prefix. It needs the EVA repo cloned at
<cwd>/EVA (the loader looks in <cwd>/EVA/EVA-CLIP/rei); run from the mteb checkout root. Nothing in mteb is edited.
"""
import argparse, os, sys
from pathlib import Path

IMAGE_TASKS = ["ShotBenchShotSizeProbe", "ShotBenchFramingProbe", "ShotBenchAngleProbe", "ShotBenchLensProbe",
               "ShotBenchCompositionProbe", "FilmShotScaleProbe", "ShotFinderStyleColourRetrieval"]


def patch_eva():
    sys.path.insert(0, str(Path.cwd() / "EVA" / "EVA-CLIP" / "rei"))
    import eva_clip
    short = lambda n: n.split("/")[-1]
    create, tok = eva_clip.create_model_and_transforms, eva_clip.get_tokenizer
    eva_clip.create_model_and_transforms = lambda n, *a, **k: create(short(n), *a, **k)
    eva_clip.get_tokenizer = lambda n, *a, **k: tok(short(n), *a, **k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model")
    ap.add_argument("-t", "--task")
    ap.add_argument("-o", "--output-folder", type=Path)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--overwrite-strategy", default="only-missing")
    ap.add_argument("--check", action="store_true", help="load the model and encode one text and one image, then exit")
    ap.add_argument("--list-tasks", action="store_true")
    a = ap.parse_args()
    if a.list_tasks:
        print("\n".join(IMAGE_TASKS)); return
    import mteb
    # The image-extra venv runs Python 3.14, where torch.compile raises; mteb compiles its cosine similarity on A100/H100
    # (retrieval tasks only). The uncompiled function gives the same values.
    import mteb.similarity_functions as _sf
    _sf._use_torch_compile = lambda: False
    if a.model.startswith("QuanSun/"):
        patch_eva()
    model = mteb.get_model(a.model, device="cuda")
    if a.check:
        import numpy as np
        from PIL import Image
        from torch.utils.data import DataLoader
        if a.model.startswith("QuanSun/"):
            import torch, xformers.ops as xops
            q = torch.randn(1, 4, 2, 8, device="cuda", dtype=torch.float16)
            print("xformers attention ok", tuple(xops.memory_efficient_attention(q, q, q).shape))
        t = DataLoader([{"text": "a close-up shot"}], collate_fn=lambda b: {"text": [x["text"] for x in b]})
        i = DataLoader([{"image": Image.new("RGB", (224, 224))}], collate_fn=lambda b: {"image": [x["image"] for x in b]})
        for name, dl in (("text", t), ("image", i)):
            out = model.get_text_embeddings(dl) if name == "text" else model.get_image_embeddings(dl)
            print(name, "embedding shape", np.asarray(out).shape)
        return
    assert a.task in IMAGE_TASKS, a.task
    from mteb import ResultCache
    tasks = mteb.get_tasks(tasks=[a.task])
    print(f"{a.task} on {a.model}, batch {a.batch_size}, results in {a.output_folder}", flush=True)
    mteb.evaluate(model, tasks, cache=ResultCache(cache_path=a.output_folder),
                  encode_kwargs={"batch_size": a.batch_size}, overwrite_strategy=a.overwrite_strategy)


if __name__ == "__main__":
    main()

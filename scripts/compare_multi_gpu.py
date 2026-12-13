"""Compare evaluating a model on several GPUs with evaluating it on one.

Each task is evaluated with `MultiProcessEncoder` on all devices, and with a single process on the first device. The
main scores and evaluation times are compared. Data loading is not timed.

Usage:
    python scripts/compare_multi_gpu.py --devices cuda:0 cuda:1
    python scripts/compare_multi_gpu.py --tasks SciFact DTD
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import mteb
from mteb.cache import ResultCache
from mteb.models import MultiProcessEncoder

# one task per task class and combination of modalities, with the number of samples in its evaluation splits
TASKS = [
    # BitextMining
    "BornholmBitextMining",  # 500 samples
    # Classification
    "Banking77Classification.v2",  # 3,076 samples
    "ESC50",  # 2,000 samples
    "DTD",  # 1,880 samples
    "HMDB51Classification",  # 1,530 samples
    "RAVDESSAVClassification",  # 1,440 samples
    # Clustering
    "ArXivHierarchicalClusteringS2S",  # 2,048 samples
    "CREMA_DClustering",  # 2,048 samples
    "RAVDESSVideoClustering",  # 1,440 samples
    "MELDEmotionAudioVideoClustering",  # 1,354 samples
    # ClusteringLegacy
    "WikiCitiesClustering",  # 3,531 samples
    "CIFAR10Clustering",  # 10,000 samples
    # ImageTextPairClassification
    "Winoground",  # 400 samples
    # MultilabelClassification
    "SciRepEvalFoSClassification",  # 2,458 samples
    "FSD50K.v2",  # 2,048 samples
    "VOC2007.v2",  # 4,952 samples
    # PairClassification
    "TwitterSemEval2015",  # 16,777 samples
    "VocalSoundPairClassification",  # 720 samples
    "HumanAnimalCartoonVPairClassification",  # 1,288 samples
    "HumanAnimalCartoonVAPairClassification",  # 1,288 samples
    # Regression
    "RuSciBenchCitedCountRegression",  # 36,454 samples
    # STS
    "STSBenchmark.v2",  # 2,847 samples
    "STS16VisualSTS",  # 1,186 samples
    # Summarization
    "SummEvalSummarization.v2",  # 100 samples
    # Retrieval
    "SciFact",  # 5,483 samples
    "Flickr30kT2IRetrieval",  # 6,000 samples
    "ROxfordEasyI2IRetrieval",  # 5,063 samples
    "VocalSoundAudioReranking",  # 4,158 samples
    "AudioCapsT2ARetrieval",  # 5,294 samples
    "SpeechCocoA2IRetrieval",  # 3,048 samples
    "XModBenchAT2IReranking",  # 3,085 samples
    "MSVDT2VRetrieval",  # 1,320 samples
    "VCDBCoreRetrieval",  # 1,056 samples
    "VGGSoundAVA2VRetrieval",  # 1,392 samples
    "AudioCapsAVVA2TRetrieval",  # 1,330 samples
    # "OmniWikiV2IRetrieval",  # 41,948 samples, the only image and video retrieval task
    # ZeroShotClassification
    "CIFAR10ZeroShot",  # 10,000 samples
    "RavdessZeroshot",  # 1,440 samples
    "HMDB51ZeroShot",  # 1,530 samples
    "WorldSenseAudioVideoZeroShot",  # 1,047 samples
]


def run(
    model: mteb.EncoderProtocol,
    tasks: list[mteb.AbsTask],
    cache: ResultCache,
    batch_size: int,
    num_proc: int | None,
) -> dict[str, dict]:
    runs = {}
    for task in tasks:
        name = task.metadata.name
        print(f"--- {name}", flush=True)
        try:
            # loaded beforehand, so that it is not included in the evaluation time
            task.load_data(num_proc=num_proc)
            result = mteb.evaluate(
                model,
                task,
                cache=cache,
                encode_kwargs={"batch_size": batch_size},
                num_proc=num_proc,
                co2_tracker=False,
            ).task_results[0]
            runs[name] = {
                "score": result.get_score(),
                "seconds": result.evaluation_time,
            }
        except Exception:
            runs[name] = {"error": traceback.format_exc()}
            print(runs[name]["error"], flush=True)
        finally:
            if task.data_loaded:
                task.unload_data()
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="jinaai/jina-embeddings-v5-omni-nano")
    parser.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"])
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--num-proc",
        type=int,
        help="Dataloader processes of each worker, which decode e.g. videos in parallel.",
    )
    parser.add_argument("--output", type=Path, default=Path("compare_multi_gpu"))
    args = parser.parse_args()

    meta = mteb.get_model_meta(args.model)
    tasks = mteb.get_tasks(tasks=args.tasks)

    # results are cached, so an interrupted run continues where it stopped
    with MultiProcessEncoder(meta, args.devices) as model:
        multi = run(
            model,
            tasks,
            ResultCache(args.output / "multi"),
            args.batch_size,
            args.num_proc,
        )
    model = meta.load_model(device=args.devices[0])
    single = run(
        model,
        tasks,
        ResultCache(args.output / "single"),
        args.batch_size,
        args.num_proc,
    )

    n = len(args.devices)
    print(
        f"\n{'task':45s} {f'score {n}x':>9s} {'score 1x':>9s} {'diff':>8s}"
        f" {f'time {n}x':>9s} {'time 1x':>9s} {'speedup':>8s}"
    )
    for task in tasks:
        name = task.metadata.name
        m, s = multi[name], single[name]
        if "error" in m or "error" in s:
            failed = " and ".join(
                label for label, r in ((f"{n}x", m), ("1x", s)) if "error" in r
            )
            print(f"{name:45s} error on {failed}")
            continue
        print(
            f"{name:45s} {m['score']:9.4f} {s['score']:9.4f} {m['score'] - s['score']:+8.4f}"
            f" {m['seconds']:8.1f}s {s['seconds']:8.1f}s {s['seconds'] / m['seconds']:7.2f}x"
        )
    summary = args.output / "summary.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps({"multi": multi, "single": single}, indent=2))
    print(f"\nSaved to {summary}")


if __name__ == "__main__":
    main()

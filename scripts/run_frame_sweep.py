"""Frame-count ablation for CinematicBench: run one (model, task, N) with exactly N uniformly sampled frames.

Called by run_cinematic_frame_sweep_slurm.sh, one array element per (model, task, N). The `mteb run` CLI cannot pass
model kwargs, so this builds the model itself with fps=None and num_frames=N (fixed-sample mode of mteb's frame
collators: always exactly N frames, uniformly spaced; fps and num_frames cannot both be set) and evaluates one task.
Results go to <output>/frames-<N>/ (one ResultCache per N), so they never overwrite the default-setting results.

  python run_frame_sweep.py --list                      # print the grid (index, model, task, N)
  python run_frame_sweep.py -m MODEL -t TASK -n 8 -o DIR [--batch-size B]
"""
import argparse, sys
from pathlib import Path

# Edit these three lists to change the grid. SBATCH --array in the slurm script must be 0..(len(MODELS)*len(TASKS)*len(NS)-1).
# model | key of its venv .venv-cinematic-<key> (built by run_cinematic_tasks_slurm.sh) | base batch size at N <= 16
MODELS = [
    ("facebook/pe-av-small", "video-tf5", 4),                  # 0.85B
    ("Qwen/Qwen3-VL-Embedding-2B", "qwen3-vl-2b", 8),          # 2.1B
    ("Haon-Chen/e5-omni-3B", "e5-omni-3b", 4),                 # 4.7B
    ("Qwen/Qwen3-VL-Embedding-8B", "qwen3-vl-8b", 4),          # 8.1B
    ("Haon-Chen/e5-omni-7B", "e5-omni-7b", 4),                 # 8.9B
]
TASKS = [  # the seven tasks with the longest clips (mean duration); all are under 12 s, MVEB's 15 s threshold selects none
    "ACaMBenchMovementProbe",        # 11.5 s
    "VADBTagProbe",                  # 11.1 s
    "CineCapBenchRetrieval",         # 6.8 s
    "CameraBenchT2VRetrieval",       # 5.7 s
    "CameraBenchCaptionSwap",        # 5.7 s
    "CameraBenchSpeedProbe",         # 5.6 s
    "CameraBenchSteadinessProbe",    # 5.5 s
]
NS = [1, 8, 16, 32, 64]  # the MVEB frame-sweep grid


def grid():
    return [(m, t, n) for m in MODELS for t in TASKS for n in NS]


def batch_for(base: int, n: int) -> int:
    """Video batches are memory heavy: halve the base batch at 32 frames and quarter it at 64."""
    return max(1, base // (4 if n >= 64 else 2 if n >= 32 else 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("-m", "--model"); ap.add_argument("-t", "--task")
    ap.add_argument("-n", "--num-frames", type=int)
    ap.add_argument("-o", "--output-folder", type=Path)
    ap.add_argument("--batch-size", type=int, default=None, help="overrides the per-model default")
    ap.add_argument("--num-proc", type=int, default=1)
    ap.add_argument("--overwrite-strategy", default="only-missing")
    a = ap.parse_args()
    if a.list:
        for i, ((m, k, b), t, n) in enumerate(grid()):
            print(f"{i}\t{m}\t{k}\t{t}\tN={n}\tbatch={batch_for(b, n)}")
        print(f"{len(grid())} runs", file=sys.stderr)
        return
    import mteb
    from mteb import ResultCache
    base = next(b for m, _, b in MODELS if m == a.model)
    batch = a.batch_size or batch_for(base, a.num_frames)
    cache = ResultCache(cache_path=a.output_folder / f"frames-{a.num_frames}")
    model = mteb.get_model(a.model, device="cuda", fps=None, num_frames=a.num_frames)
    tasks = mteb.get_tasks(tasks=[a.task])
    print(f"{a.task} on {a.model} with exactly {a.num_frames} frames, batch {batch}", flush=True)
    mteb.evaluate(model, tasks, cache=cache, encode_kwargs={"batch_size": batch}, num_proc=a.num_proc,
                  overwrite_strategy=a.overwrite_strategy)


if __name__ == "__main__":
    main()

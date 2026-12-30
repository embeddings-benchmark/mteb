#!/usr/bin/env python3
"""
Runner for large models requiring flash attention to fit on a single GPU.

The mteb CLI's --device flag only accepts int values (GPU index), so there is
no way to pass model_kwargs through it. This script uses the mteb Python API
directly to load with flash_attention_2 + bfloat16, which keeps activation
memory O(n) rather than O(n²) and allows a 27B model to fit on one 80GB H100.
"""

import argparse

import mteb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model", required=True)
    parser.add_argument("-t", "--tasks", nargs="+", required=True)
    parser.add_argument("--output_folder", default="results")
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    meta = mteb.get_model_meta(args.model, args.model_revision)
    model = meta.load_model(
        device="cuda",
        model_kwargs={
            "torch_dtype": "bfloat16",
            "attn_implementation": "sdpa",
        },
    )

    tasks = mteb.get_tasks(tasks=args.tasks)
    evaluation = mteb.MTEB(tasks=tasks)
    run_kwargs = {}
    if args.batch_size is not None:
        run_kwargs["batch_size"] = args.batch_size
    evaluation.run(model, output_folder=args.output_folder, **run_kwargs)


if __name__ == "__main__":
    main()

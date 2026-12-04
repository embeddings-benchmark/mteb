import argparse
import json
import logging
import sys
from pathlib import Path

from huggingface_hub import scan_cache_dir

from mteb import get_model, get_model_meta
from mteb.models.get_model_meta import MODEL_REGISTRY

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


def teardown_function(revision: str):
    """Teardown function to delete the model revision from the cache."""
    delete_strategy = scan_cache_dir().delete_revisions(revision)
    logger.info("Will free " + delete_strategy.expected_freed_size_str)
    delete_strategy.execute()


def get_model_below_n_param_threshold(model_name: str, threshold: float = 2e9) -> str:
    """Test that we can get all models with a number of parameters below a threshold."""
    model_meta = get_model_meta(model_name=model_name)
    assert model_meta is not None
    if model_meta.n_parameters is not None:
        if model_meta.n_parameters >= threshold:
            return "Over threshold. Not tested."
        if "API" in model_meta.framework:
            try:
                m = get_model(model_name)
                if m is not None:
                    del m
                    return "None"
            except Exception as e:
                logger.warning(f"Failed to load model {model_name} with error {e}")
                return str(e)
        try:
            m = get_model(model_name)
            if m is not None:
                revision = m.mteb_model_meta.revision
                teardown_function(revision)
                del m
                return "None"
        except Exception as e:
            logger.warning(f"Failed to load model {model_name} with error {e}")
            return str(e)
    return "n_parameters not specified. Not tested."


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--omit_previous_success",
        action="store_true",
        default=False,
        help="Omit models that have been successfully loaded in the past",
    )
    parser.add_argument(
        "--run_missing",
        action="store_true",
        default=False,
        help="Run the missing models in the registry that are missing from existing results.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        nargs="+",
        default=None,
        help="Run the script for specific model names, e.g. model_1, model_2",
    )
    parser.add_argument(
        "--model_name_file",
        type=str,
        default=None,
        help="Filename containing newline-separated model names to test.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    output_file = Path(__file__).parent / "model_load_failures.json"

    args = parse_args()

    # Load existing results if the file exists
    results = {}
    if output_file.exists():
        with output_file.open("r", encoding="utf-8") as f:
            results = json.load(f)

    if args.model_name:
        all_model_names = args.model_name
    elif args.model_name_file:
        all_model_names = []
        model_name_file = Path(args.model_name_file)
        if model_name_file.exists():
            with model_name_file.open(encoding="utf-8") as f:
                all_model_names = [
                    line.strip() for line in f.read().splitlines() if line.strip()
                ]
        else:
            logger.warning(
                f"Model name file {args.model_name_file} does not exist. Exiting."
            )
            sys.exit(1)
    else:
        omit_keys = []
        if args.run_missing:
            omit_keys = list(results.keys())
        elif args.omit_previous_success:
            omit_keys = [k for k, v in results.items() if v == "None"]

        all_model_names = list(set(MODEL_REGISTRY.keys()) - set(omit_keys))

    for model_name in all_model_names:
        error_msg = get_model_below_n_param_threshold(model_name)
        results[model_name] = error_msg

        results = dict(sorted(results.items()))

        # Write the results to the file after each iteration
        with output_file.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=4)

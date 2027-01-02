"""tests for the MTEB CLI"""

import io
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import yaml

import mteb
from mteb.cli.build_cli import (
    _available_benchmarks,
    _available_tasks,
    _create_meta,
    _leaderboard,
    _mock_run,
    build_cli,
    evaluate,
    main,
)
from mteb.cli.generate_model_card import generate_model_card
from mteb.mocks.mock_run import MockRunResults
from mteb.models import OpenAIAPIEncodeWrapper


def test_available_tasks(capsys: pytest.CaptureFixture[str]):
    args = Namespace(
        categories=None,
        task_types=None,
        languages=None,
        tasks=None,
    )
    _available_tasks(args=args)

    captured = capsys.readouterr()
    assert "LccSentimentClassification" in captured.out, (
        "Sample task LccSentimentClassification task not found in available tasks"
    )


def test_available_benchmarks(capsys: pytest.CaptureFixture[str]):
    args = Namespace(benchmarks=None)
    _available_benchmarks(args=args)

    captured = capsys.readouterr()
    assert "MTEB(eng, v1)" in captured.out, (
        "Sample benchmark MTEB(eng, v1) task not found in available benchmarks"
    )


def test_available_benchmarks_preserves_task_order(capsys: pytest.CaptureFixture[str]):
    benchmark = mteb.get_benchmark("BEIR")
    tasks = benchmark.tasks

    _available_benchmarks(Namespace(benchmarks=["BEIR"]))

    output = capsys.readouterr().out
    assert output.index("ArguAna") < output.index("TRECCOVID")
    assert benchmark.tasks is tasks


run_task_fixures = [
    (
        "sentence-transformers/all-MiniLM-L6-v2",
        "BornholmBitextMining",
        "8b3219a92973c328a8e22fadcfa821b5dc75636a",
    ),
]


@pytest.mark.parametrize(
    ("model_name", "task_name", "model_revision"), run_task_fixures
)
def test_run_task(
    model_name: str,
    task_name: str,
    model_revision: str,
    tmp_path: Path,
):
    args = Namespace(
        model=model_name,
        tasks=[task_name],
        model_revision=model_revision,
        output_folder=tmp_path.as_posix(),
        device=None,
        categories=None,
        task_types=None,
        languages=None,
        batch_size=None,
        verbosity=3,
        co2_tracker=None,
        overwrite_strategy="always",
        eval_splits=None,
        prediction_folder=None,
        benchmarks=None,
        overwrite=False,
        save_predictions=None,
        num_proc=None,
        openai_compatible_endpoint=None,
    )

    evaluate(args)

    model_name_as_path = model_name.replace("/", "__").replace(" ", "_")
    results_path = tmp_path / "results" / model_name_as_path / model_revision
    assert results_path.exists(), "Output folder not created"
    assert "model_meta.json" in [f.name for f in list(results_path.glob("*.json"))], (
        "model_meta.json not found in output folder"
    )
    assert f"{task_name}.json" in [f.name for f in list(results_path.glob("*.json"))], (
        f"{task_name} not found in output folder"
    )


def test_evaluate_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """`--openai-compatible-endpoint` evaluates the served model through OpenAIAPIEncodeWrapper."""
    # `--api-key` takes precedence over the environment variable
    monkeypatch.setenv("OPENAI_API_KEY", "env-secret")
    args = build_cli().parse_args(
        [
            "evaluate",
            "-m",
            "org/served-model",
            "--model-revision",
            "r1",
            "-t",
            "BornholmBitextMining",
            "--output-folder",
            tmp_path.as_posix(),
            "--openai-compatible-endpoint",
            "http://localhost:8000/v1/",
            "--api-key",
            "secret",
            "--timeout",
            "10",
            "--max-retries",
            "5",
            "--no-verify-ssl",
            "--max-length",
            "128",
            "--no-chat-template",
        ]
    )
    models_response = MagicMock()
    models_response.json.return_value = {"data": [{"id": "org/served-model"}]}

    with (
        patch("mteb.models.openai_wrappers.requests.get", return_value=models_response),
        patch("mteb.cli.build_cli.mteb.evaluate") as mock_evaluate,
    ):
        args.func(args)

    model = mock_evaluate.call_args.args[0]
    assert isinstance(model, OpenAIAPIEncodeWrapper)
    assert model.endpoint_url == "http://localhost:8000/v1"
    assert model.api_key == "secret"
    assert model.timeout == 10
    assert model.max_retries == 5
    assert model.verify_ssl is False
    assert model.max_length == 128
    assert model.use_chat_template is False
    assert model.mteb_model_meta.name == "org/served-model"
    assert model.mteb_model_meta.revision == "r1"


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (
            [],
            {
                "models": None,
                "tasks": None,
                "create_pr": False,
                "message": None,
                "load_experiments": "no_experiments",
            },
        ),
        (
            ["-m", "org/model1", "org/model2", "-t", "ArguAna", "--create-pr"]
            + ["--message", "Add ArguAna results"]
            + ["--load-experiments", "match_kwargs"],
            {
                "models": ["org/model1", "org/model2"],
                "tasks": ["ArguAna"],
                "create_pr": True,
                "message": "Add ArguAna results",
                "load_experiments": "match_kwargs",
            },
        ),
    ],
)
def test_submit_results_cli(argv: list[str], expected: dict[str, Any], tmp_path: Path):
    args = build_cli().parse_args(
        ["submit-results", "--output-folder", tmp_path.as_posix(), *argv]
    )

    with patch("mteb.cli.build_cli.ResultCache.submit_results") as mock_submit:
        args.func(args)

    mock_submit.assert_called_once_with(
        expected["models"],
        tasks=expected["tasks"],
        create_pr=expected["create_pr"],
        message=expected["message"],
        load_experiments=expected["load_experiments"],
    )


def test_create_meta_requires_model_name(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as exc:
        build_cli().parse_args(["create-model-results", "--results-folder", "results"])

    assert exc.value.code == 2
    assert (
        "the following arguments are required: --model-name" in capsys.readouterr().err
    )


def test_create_meta(tmp_path: Path):
    """Test create_meta function directly as well as through the command line interface"""
    test_folder = Path(__file__).parent
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    output_folder = test_folder / "create_meta"
    output_path = tmp_path / "model_card.md"

    args = Namespace(
        model_name=model_name,
        results_folder=output_folder,
        output_path=output_path,
        overwrite=True,
        from_existing=None,
        tasks=None,
        benchmarks=None,
    )

    _create_meta(args)

    assert output_path.exists(), "Output file not created"

    with output_path.open("r", encoding="utf-8") as f:
        meta = f.read()
        meta = meta[meta.index("---") + 3 : meta.index("---", meta.index("---") + 3)]
        frontmatter = yaml.safe_load(meta)

    with (output_folder / "model_card_gold.md").open("r", encoding="utf-8") as f:
        gold = f.read()
        gold = gold[gold.index("---") + 3 : gold.index("---", gold.index("---") + 3)]
        frontmatter_gold = yaml.safe_load(gold)

    # compare the frontmatter (ignoring the order of keys and other elements)
    for key in frontmatter_gold:
        assert key in frontmatter, f"Key {key} not found in output"

        assert frontmatter[key] == frontmatter_gold[key], (
            f"Value for {key} does not match"
        )

    # ensure that the command line interface works as well
    command = [
        sys.executable,
        "-m",
        "mteb",
        "create-model-results",
        "--model-name",
        model_name,
        "--results-folder",
        output_folder.as_posix(),
        "--output-path",
        output_path.as_posix(),
        "--overwrite",
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 0, "Command failed"


def test_create_meta_uses_selected_benchmarks(tmp_path: Path):
    """--benchmarks should only pass the named benchmarks to the model card"""
    args = Namespace(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        results_folder=Path(__file__).parent / "create_meta",
        output_path=tmp_path / "model_card.md",
        overwrite=True,
        from_existing=None,
        tasks=None,
        benchmarks=["MTEB(eng, v2)"],
    )

    with patch("mteb.cli.build_cli.generate_model_card") as mock_generate:
        _create_meta(args)

    benchmarks = mock_generate.call_args.kwargs["benchmarks"]
    assert [b.name for b in benchmarks] == ["MTEB(eng, v2)"]
    assert mock_generate.call_args.kwargs["add_table_to_model_card"]

    args.benchmarks = None
    with patch("mteb.cli.build_cli.generate_model_card") as mock_generate:
        _create_meta(args)

    assert not mock_generate.call_args.kwargs["add_table_to_model_card"]


def test_create_meta_does_not_repeat_the_mteb_tag(tmp_path: Path):
    """Regenerating a model card should not add the mteb tag a second time"""
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    first, second = tmp_path / "first.md", tmp_path / "second.md"

    generate_model_card(model_name, output_path=first)
    generate_model_card(
        model_name, existing_model_card_id_or_path=first, output_path=second
    )

    # read the raw front matter, as ModelCard.load drops duplicates itself
    front_matter = yaml.safe_load(second.read_text().split("---")[1])
    assert front_matter["tags"] == ["mteb"]


@pytest.mark.parametrize(
    ("existing_readme_name", "gold_readme_name"),
    [
        ("existing_readme.md", "model_card_gold_existing.md"),
        ("model_card_without_frontmatter.md", "model_card_gold_without_frontmatter.md"),
    ],
)
def test_create_meta_from_existing(  # noqa: PLR0914
    existing_readme_name: str, gold_readme_name: str, tmp_path: Path
):
    """Test create_meta function directly as well as through the command line interface"""
    test_folder = Path(__file__).parent
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    output_folder = test_folder / "create_meta"
    output_path = tmp_path / "model_card.md"
    existing_readme = output_folder / existing_readme_name

    args = Namespace(
        model_name=model_name,
        results_folder=output_folder,
        output_path=output_path,
        overwrite=True,
        from_existing=str(existing_readme),
        tasks=None,
        benchmarks=None,
    )

    _create_meta(args)

    assert output_path.exists(), "Output file not created"

    yaml_start_sep = "---"
    yaml_end_sep = "\n---\n"  # newline to avoid matching "---" in the content

    with output_path.open("r", encoding="utf-8") as f:
        meta = f.read()
        start_yaml = meta.index(yaml_start_sep) + len(yaml_start_sep)
        end_yaml = meta.index(yaml_end_sep, start_yaml)
        readme_output = meta[end_yaml + len(yaml_end_sep) :]
        meta = meta[start_yaml:end_yaml]
        frontmatter = yaml.safe_load(meta)

    with (output_folder / gold_readme_name).open("r", encoding="utf-8") as f:
        gold = f.read()
        start_yaml = gold.index(yaml_start_sep) + len(yaml_start_sep)
        end_yaml = gold.index(yaml_end_sep, start_yaml)
        gold_readme = gold[end_yaml + len(yaml_end_sep) :]
        gold = gold[start_yaml:end_yaml]
        frontmatter_gold = yaml.safe_load(gold)

    # compare the frontmatter (ignoring the order of keys and other elements)
    for key in frontmatter_gold:
        assert key in frontmatter, f"Key {key} not found in output"

        assert frontmatter[key] == frontmatter_gold[key], (
            f"Value for {key} does not match"
        )
    assert readme_output == gold_readme
    # ensure that the command line interface works as well
    command = [
        sys.executable,
        "-m",
        "mteb",
        "create-model-results",
        "--model-name",
        model_name,
        "--results-folder",
        output_folder.as_posix(),
        "--output-path",
        output_path.as_posix(),
        "--from-existing",
        existing_readme.as_posix(),
        "--overwrite",
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == 0, "Command failed"


def test_leaderboard_help():
    """Test that leaderboard help command works."""
    command = [sys.executable, "-m", "mteb", "leaderboard", "--help"]
    result = subprocess.run(command, check=False, capture_output=True, text=True)

    assert result.returncode == 0, "Leaderboard help command failed"
    assert "--cache-path" in result.stdout, "--cache-path option not found in help"
    assert "--host" in result.stdout, "--host option not found in help"
    assert "--port" in result.stdout, "--port option not found in help"
    assert "--share" in result.stdout, "--share option not found in help"
    assert "Path to the cache folder containing model results" in result.stdout, (
        "Cache path description not found"
    )


@pytest.mark.parametrize(
    ("cache_path_input", "host", "port", "share", "test_description"),
    [
        ("custom", "localhost", 8080, True, "custom cache path"),
        (None, "127.0.0.1", 7860, False, "default cache path"),
    ],
)
def test_leaderboard_cache_paths(
    tmp_path: Path, cache_path_input, host, port, share, test_description
):
    """Test leaderboard with different cache path configurations."""

    # Set up cache path based on parameter
    if cache_path_input == "custom":
        custom_cache = tmp_path / "my_results"
        custom_cache.mkdir(exist_ok=True)
        cache_path = str(custom_cache)
        expected_cache_path = custom_cache
    else:
        cache_path = None
        from mteb.cache import ResultCache

        expected_cache_path = ResultCache().default_cache_path

    # Mock the get_leaderboard_app function and the gradio app
    mock_app = MagicMock()
    mock_app.launch = MagicMock()

    # Create a mock function that captures the cache argument and returns our mock app
    def mock_get_app_func(cache, rebuild=False):
        # Store the cache for verification
        mock_get_app_func.called_with_cache = cache
        mock_get_app_func.called_with_rebuild = rebuild
        return mock_app

    # Patch the local import inside _leaderboard function
    with patch.dict(
        "sys.modules",
        {"mteb.leaderboard": MagicMock(get_leaderboard_app=mock_get_app_func)},
    ):
        args = Namespace(
            cache_path=cache_path,
            host=host,
            port=port,
            share=share,
            rebuild=False,
        )

        _leaderboard(args)

        # Verify get_leaderboard_app was called with a cache that has the correct path
        assert hasattr(mock_get_app_func, "called_with_cache"), (
            "get_leaderboard_app was not called"
        )
        cache_instance = mock_get_app_func.called_with_cache
        assert cache_instance.cache_path == expected_cache_path, (
            f"Expected cache path {expected_cache_path}, got {cache_instance.cache_path}"
        )

        # Verify launch parameters
        mock_app.launch.assert_called_once_with(
            server_name=host,
            server_port=port,
            share=share,
            head='\n    <link href="https://cdn.jsdelivr.net/npm/tailwindcss@2.2.19/dist/tailwind.min.css" rel="stylesheet">\n    ',
        )


def test_leaderboard_cli_integration():
    """Test the full CLI command integration."""
    # Test that the command is recognized by the CLI
    command = [sys.executable, "-m", "mteb", "--help"]
    result = subprocess.run(command, check=False, capture_output=True, text=True)

    assert result.returncode == 0
    assert "leaderboard" in result.stdout, "Leaderboard command not found in main help"


@pytest.mark.parametrize("command", ["evaluate", "run"])
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("cpu", "cpu"),
        ("cuda", "cuda"),
        ("cuda:1", "cuda:1"),
        ("0", "cuda:0"),
        ("1", "cuda:1"),
    ],
)
def test_evaluate_cli(command: str, raw: str, expected: str):
    """``mteb evaluate`` and its alias ``mteb run`` parse the same way and call ``evaluate``.

    ``--device`` must accept the same device strings as model loaders. The flag
    used to be ``type=int``, so ``--device cpu`` was rejected and ``--device 0``
    was passed through as an int. Loaders such as Ops-MM then crash on
    ``device.startswith("cuda")``.
    """
    args = build_cli().parse_args([command, "-m", "dummy", "--device", raw])

    assert args.func is evaluate
    assert args.model == "dummy"
    assert args.device == expected
    assert isinstance(args.device, str)


@pytest.mark.parametrize("command", ["evaluate", "run"])
def test_evaluate_cli_requires_a_model(
    command: str, capsys: pytest.CaptureFixture[str]
):
    """``mteb evaluate`` without ``--model`` exits with usage, not a ``TypeError`` from the model loader."""
    with pytest.raises(SystemExit) as exc:
        build_cli().parse_args([command, "-t", "STS12"])

    assert exc.value.code == 2
    assert "the following arguments are required: -m/--model" in capsys.readouterr().err


@pytest.mark.parametrize(("raw", "expected"), [("cpu", "cpu"), ("1", "cuda:1")])
def test_mock_run_cli_device(raw: str, expected: str):
    """``mteb mock-run --device`` reads a bare GPU index like ``evaluate`` does."""
    args = build_cli().parse_args(["mock-run", "-m", "dummy", "--device", raw])

    assert args.device == expected


def test_mock_run_cli(tmp_path: Path):
    """Test the mock-run subcommand."""

    args = Namespace(
        model="sentence-transformers/all-MiniLM-L6-v2",
        model_revision="8b3219a92973c328a8e22fadcfa821b5dc75636a",
        device=None,
        verbosity=2,
    )

    orig_cwd = Path.cwd()
    try:
        os.chdir(tmp_path)
        _mock_run(args)
        assert (tmp_path / "mteb_mock_run_results.md").exists(), (
            "mteb_mock_run_results.md not created in output folder"
        )
    finally:
        os.chdir(orig_cwd)


@pytest.mark.parametrize(
    ("encoding", "errors"), [("cp1252", "strict"), ("utf-8", "surrogateescape")]
)
def test_mock_run_with_redirected_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encoding: str, errors: str
):
    """Redirected summaries use UTF-8 and preserve the stream's error handler."""
    output = io.BytesIO()
    stream = io.TextIOWrapper(output, encoding=encoding, errors=errors)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(
        sys, "argv", ["mteb", "mock-run", "-m", "mteb/baseline-random-encoder"]
    )
    monkeypatch.chdir(tmp_path)

    results = MockRunResults(model_name="my-model", task_results={})
    with patch("mteb.cli.build_cli.mock_run", return_value=results):
        main()
    sys.stdout.flush()

    assert stream.errors == errors
    assert "✓ `my-model` passed" in output.getvalue().decode("utf-8")


def test_cli_without_a_command_exits(capsys: pytest.CaptureFixture[str]):
    """`mteb` with no subcommand should exit with usage, not AttributeError."""
    with pytest.raises(SystemExit) as exc:
        build_cli().parse_args([])

    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "the following arguments are required: command" in captured.err
    for subcommand in (
        "evaluate",
        "run",
        "available-tasks",
        "available-benchmarks",
        "create-model-results",
        "submit-results",
        "leaderboard",
        "mock-run",
    ):
        assert subcommand in captured.err

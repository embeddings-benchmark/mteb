"""User errors at the CLI boundary exit with the message, not a traceback."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from mteb.cli.build_cli import main


def test_an_existing_output_path_exits_with_the_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    output_path = tmp_path / "model_card.md"
    output_path.write_text("existing", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mteb",
            "create-model-results",
            "--model-name",
            "some-model",
            "--output-path",
            str(output_path),
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 1
    assert "use --overwrite to overwrite" in capsys.readouterr().err


def test_a_missing_leaderboard_dependency_exits_with_the_message(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing_dependency(args: object) -> None:
        raise ImportError("install 'mteb[leaderboard]'")

    monkeypatch.setattr(sys, "argv", ["mteb", "leaderboard"])
    monkeypatch.setattr("mteb.cli.build_cli._leaderboard", missing_dependency)

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 1
    assert "mteb[leaderboard]" in capsys.readouterr().err

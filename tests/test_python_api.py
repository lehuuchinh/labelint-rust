from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import labelint

FIXTURES = Path(__file__).parent / "fixtures"


def test_lint_clean() -> None:
    report = labelint.lint(FIXTURES / "clean")
    assert isinstance(report, dict)
    assert report["issues"] == []


def test_lint_broken() -> None:
    report = labelint.lint(FIXTURES / "broken", deep=True)
    assert isinstance(report, dict)
    assert len(report["issues"]) > 0


def test_lint_extra_args() -> None:
    report = labelint.lint(FIXTURES / "broken", args=["--allow", "missing-image"])
    assert isinstance(report, dict)
    assert all(issue["rule"] != "missing-image" for issue in report["issues"])


def test_lint_missing_path() -> None:
    with pytest.raises(RuntimeError) as exc_info:
        labelint.lint(FIXTURES / "does-not-exist")
    assert str(exc_info.value)


def test_stats_clean() -> None:
    summary = labelint.stats(FIXTURES / "clean")
    assert isinstance(summary, dict)
    assert "format" in summary


def test_stats_missing_path() -> None:
    with pytest.raises(RuntimeError) as exc_info:
        labelint.stats(FIXTURES / "does-not-exist")
    assert str(exc_info.value)


def test_python_m_labelint() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "labelint", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert res.stdout.strip().startswith("labelint ")


def test_lint_file_name_outside_ascii(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    (tmp_path / "data.yaml").write_text("names: [dog]\ntrain: images\n")
    (tmp_path / "images" / "chó.png").write_bytes(b"not a png")
    (tmp_path / "labels" / "chó.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    report = labelint.lint(tmp_path)
    assert {Path(issue["image"]).name for issue in report["issues"]} == {"chó.png"}

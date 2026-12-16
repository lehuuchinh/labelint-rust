"""Python wrapper for the ``labelint`` CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import Any, Sequence

__all__ = ["lint", "stats"]


def _exe_name() -> str:
    return "labelint.exe" if sys.platform == "win32" else "labelint"


def _find_binary() -> str:
    """Locate the ``labelint`` executable installed alongside this package."""
    exe = _exe_name()
    candidates: list[Path] = []

    scripts = sysconfig.get_path("scripts")
    if scripts:
        candidates.append(Path(scripts) / exe)

    if sys.executable:
        candidates.append(Path(sys.executable).resolve().parent / exe)

    user_scheme = "nt_user" if os.name == "nt" else "posix_user"
    try:
        user_scripts = sysconfig.get_path("scripts", user_scheme)
    except KeyError:
        user_scripts = None
    if user_scripts:
        candidates.append(Path(user_scripts) / exe)

    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    on_path = shutil.which(exe)
    if on_path:
        return on_path

    raise FileNotFoundError(f"Could not find the {exe!r} executable")


def _run(args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_find_binary(), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def lint(
    path: str | os.PathLike[str],
    *,
    deep: bool = False,
    args: Sequence[str] = (),
) -> dict[str, Any]:
    """Run ``labelint lint`` and return the parsed JSON report.

    Exit code 0 (clean) and exit code 1 (issues found) both return the report.
    Exit code 2 (or any other non-zero error) raises ``RuntimeError`` with stderr.
    """
    cmd = ["lint", os.fspath(path), "--output", "json"]
    if deep:
        cmd.append("--deep")
    cmd.extend(args)

    result = _run(cmd)
    if result.returncode not in (0, 1):
        msg = result.stderr.strip() or f"labelint exited with code {result.returncode}"
        raise RuntimeError(msg)

    return json.loads(result.stdout)


def stats(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Run ``labelint stats`` and return the parsed JSON summary."""
    result = _run(["stats", os.fspath(path), "--output", "json"])
    if result.returncode != 0:
        msg = result.stderr.strip() or f"labelint exited with code {result.returncode}"
        raise RuntimeError(msg)

    return json.loads(result.stdout)

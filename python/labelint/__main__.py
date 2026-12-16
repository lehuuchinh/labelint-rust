"""Entry point for ``python -m labelint``."""

from __future__ import annotations

import subprocess
import sys

from . import _find_binary


def main() -> int:
    result = subprocess.run([_find_binary(), *sys.argv[1:]], check=False)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())

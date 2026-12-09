from __future__ import annotations

import os
import subprocess
import sys

from .bridge import find_cli_path


def main() -> int:
    try:
        cli = find_cli_path()
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    if not os.access(cli, os.X_OK):
        try:
            os.chmod(cli, cli.stat().st_mode | 0o111)
        except OSError:
            pass

    argv = [str(cli), *sys.argv[1:]]
    if hasattr(os, "execv"):
        os.execv(str(cli), argv)
    completed = subprocess.run(argv)
    return int(completed.returncode)


if __name__ == "__main__":
    raise SystemExit(main())

"""Enable running driftwatch via `python -m driftwatch`."""

import sys

from driftwatch.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

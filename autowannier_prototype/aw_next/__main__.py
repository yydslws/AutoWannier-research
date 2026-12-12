"""Module entrypoint for `python3 -m aw_next`."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())

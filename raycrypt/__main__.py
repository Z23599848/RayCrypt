"""Allow running the CLI via `python -m raycrypt`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

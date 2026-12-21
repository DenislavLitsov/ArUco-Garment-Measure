"""CLI and backwards-compatible Python entry point."""

from garment_measure import IDS, measure
from garment_measure.cli import main

__all__ = ["IDS", "main", "measure"]

if __name__ == "__main__":
    raise SystemExit(main())

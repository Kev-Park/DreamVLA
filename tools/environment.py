"""Bootstrap environment commands before the lightweight DreamVLA package is installed."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dreamvla.environments import main

if __name__ == "__main__":
    raise SystemExit(main())

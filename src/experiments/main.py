"""Experimental entry only; the protected baseline main is unchanged."""

import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
for location in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

COMMANDS = {
    "best": ("src.experiments.best", "run_best"),
    "server": ("src.experiments.server", "main"),
}


def main():
    """Dispatch experiments lazily without changing the baseline entry."""
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print("Usage: python src/experiments/main.py [mode] [arguments]")
        print("Modes: best (default), server")
        print("Pure FMRec: python src/main.py baseline [arguments]")
        return
    mode = "best"
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        mode = sys.argv.pop(1)
    if mode not in COMMANDS:
        raise SystemExit("Unknown experiment mode: " + mode)
    module, function = COMMANDS[mode]
    getattr(importlib.import_module(module), function)()


if __name__ == "__main__":
    main()

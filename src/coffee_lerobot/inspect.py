from __future__ import annotations

import argparse
import json
from pathlib import Path

from coffee_lerobot.raw import summarize_source


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the raw open_coffee_machine dataset.")
    parser.add_argument("input_root", nargs="?", default="open_coffee_machine", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = summarize_source(args.input_root)
    print(json.dumps(summary, indent=2))

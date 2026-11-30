"""Materialize the pinned and licensed KanjiVG input during the Vercel build."""

from pathlib import Path

from ..data import fetch


def main():
    fetch(Path("data/kanjivg.zip"))


if __name__ == "__main__":
    main()

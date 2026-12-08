"""
TinyStories data loader for the Scaling Laws for Neural Language Models project.

This module provides the small interface expected by scaffold.py:

    import dml_data
    corpus = dml_data.load("tinystories")
    stories = corpus.stories

The loader streams the public TinyStories training split from Hugging Face
and caches the selected stories locally. It intentionally loads a bounded
character budget rather than downloading the entire dataset.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List


_DATASET_ID = "roneneldan/TinyStories"
_DEFAULT_MAX_CHARS = 3_000_000
_CACHE_VERSION = 1


@dataclass
class Corpus:
    """Container returned by :func:`load`, compatible with scaffold.py."""

    stories: List[str]


def _cache_directory() -> Path:
    """Return a writable per-user cache directory."""
    override = os.environ.get("DML_DATA_CACHE")
    if override:
        return Path(override).expanduser()

    # Use the conventional cache location on Windows, macOS, and Linux.
    return Path.home() / ".cache" / "dml_data"


def _cache_path(name: str, split: str, max_chars: int) -> Path:
    """Build a cache filename that reflects the dataset and size settings."""
    safe_name = name.lower().replace("/", "_")
    safe_split = split.lower().replace("/", "_")
    return _cache_directory() / (
        f"{safe_name}_{safe_split}_{max_chars}_v{_CACHE_VERSION}.jsonl"
    )


def _read_cache(path: Path) -> List[str]:
    """Read cached stories from a JSON Lines file."""
    stories: List[str] = []
    with path.open("r", encoding="utf-8") as cache_file:
        for line in cache_file:
            if line.strip():
                item = json.loads(line)
                if isinstance(item, str) and item:
                    stories.append(item)
    return stories


def _write_cache(path: Path, stories: List[str]) -> None:
    """Write stories atomically so an interrupted run cannot corrupt the cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8", newline="\n") as cache_file:
        for story in stories:
            cache_file.write(json.dumps(story, ensure_ascii=False) + "\n")

    temporary_path.replace(path)


def load(
    name: str = "tinystories",
    *,
    max_chars: int = _DEFAULT_MAX_CHARS,
    split: str = "train",
) -> Corpus:
    """
    Load a bounded collection of TinyStories stories.

    Parameters
    ----------
    name:
        Dataset name. Currently only ``"tinystories"`` is supported.
    max_chars:
        Approximate minimum number of raw story characters to collect.
        The final story may take the total slightly above this value.
        The default (3,000,000) leaves at least 2,400,000 characters for
        training after scaffold.py reserves 300,000 each for validation
        and test.
    split:
        Hugging Face dataset split to stream. The project uses ``"train"``.

    Returns
    -------
    Corpus
        An object whose ``stories`` attribute is a list of story strings.

    Notes
    -----
    The first call requires an internet connection and the ``datasets``
    package. The resulting selected stories are cached locally; subsequent
    calls with the same settings read from that cache.
    """
    normalized_name = name.strip().lower()

    if normalized_name not in {"tinystories", "tiny_stories"}:
        raise ValueError(
            f"Unsupported dataset {name!r}. This project supports 'tinystories'."
        )

    if not isinstance(max_chars, int) or max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")

    if not isinstance(split, str) or not split.strip():
        raise ValueError("split must be a non-empty string.")

    split = split.strip()
    cache_path = _cache_path("tinystories", split, max_chars)

    # Reuse the local copy when it is already available.
    if cache_path.is_file():
        cached_stories = _read_cache(cache_path)
        if cached_stories:
            return Corpus(stories=cached_stories)

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "The TinyStories loader requires the Hugging Face 'datasets' "
            "package. Install it with:\n\n"
            "    python -m pip install datasets\n\n"
            "Then run scaffold.py again."
        ) from exc

    print(
        f"Loading {_DATASET_ID!r} ({split!r} split) from Hugging Face. "
        "The first run requires an internet connection."
    )

    try:
        dataset = load_dataset(
            _DATASET_ID,
            split=split,
            streaming=True,
        )

        stories: List[str] = []
        collected_chars = 0

        for row in dataset:
            story = row.get("text")

            if not isinstance(story, str):
                continue

            story = story.strip()
            if not story:
                continue

            stories.append(story)
            collected_chars += len(story)

            if collected_chars >= max_chars:
                break

    except Exception as exc:
        raise RuntimeError(
            "Unable to download/read TinyStories from Hugging Face. "
            "Check your internet connection and try again. If the problem "
            "persists, verify that the Hugging Face dataset "
            f"{_DATASET_ID!r} is accessible. Original error: {exc}"
        ) from exc

    if not stories:
        raise RuntimeError(
            "The TinyStories dataset returned no usable stories. "
            "Check the dataset split and your internet connection."
        )

    _write_cache(cache_path, stories)

    print(
        f"Loaded {len(stories):,} stories "
        f"({collected_chars:,} characters). Cached at: {cache_path}"
    )

    return Corpus(stories=stories)

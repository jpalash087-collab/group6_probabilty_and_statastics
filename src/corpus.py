"""Corpus loading, Project Gutenberg cleaning, tokenization, and train/test splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import re

BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"

_START_RE = re.compile(r"\*\*\*\s*START OF (?:THE |THIS )?PROJECT GUTENBERG.*?\*\*\*", re.IGNORECASE | re.DOTALL)
_END_RE = re.compile(r"\*\*\*\s*END OF (?:THE |THIS )?PROJECT GUTENBERG.*", re.IGNORECASE | re.DOTALL)
_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Capt|Col|Gen|Lt|Rev|Hon|etc|e\.g|i\.e)\.", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


@dataclass(frozen=True)
class CorpusData:
    """Container for tokenized train/test sentences and corpus metadata."""

    train_sentences: list[list[str]]
    test_sentences: list[list[str]]
    book_stats: dict[str, dict[str, int]]


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove Project Gutenberg header and footer boilerplate if present."""
    start_match = _START_RE.search(text)
    if start_match:
        text = text[start_match.end():]
    end_match = _END_RE.search(text)
    if end_match:
        text = text[:end_match.start()]
    return text.strip()


def tokenize_sentences(text: str, min_sentence_len: int = 2) -> list[list[str]]:
    """Split raw text into lowercase word-tokenized sentences."""
    cleaned = strip_gutenberg_boilerplate(text)
    # Normalize whitespace and protect common abbreviations from sentence splits.
    normalized = re.sub(r"\s+", " ", cleaned)
    protected = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), normalized)

    sentences: list[list[str]] = []
    for raw_sent in _SENT_SPLIT_RE.split(protected):
        restored = raw_sent.replace("<DOT>", ".")
        tokens = _TOKEN_RE.findall(restored.lower())
        if len(tokens) >= min_sentence_len:
            sentences.append(tokens)
    return sentences


def load_corpus_from_dir(
    data_dir: Path,
    train_ratio: float = 0.85,
    block_size: int = 20,
    seed: int = 42,
) -> CorpusData:
    """Load all .txt files in data_dir, tokenize sentences, and create a block-stratified split."""
    txt_files = sorted(data_dir.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {data_dir}")

    all_blocks: list[list[list[str]]] = []
    book_stats: dict[str, dict[str, int]] = {}

    for path in txt_files:
        raw = path.read_text(encoding="utf-8", errors="replace")
        sents = tokenize_sentences(raw)
        n_tokens = sum(len(s) for s in sents)
        book_stats[path.stem] = {"sentences": len(sents), "tokens": n_tokens}
        for i in range(0, len(sents), block_size):
            all_blocks.append(sents[i : i + block_size])

    rng = random.Random(seed)
    indices = list(range(len(all_blocks)))
    rng.shuffle(indices)

    split_idx = int(len(indices) * train_ratio)
    train_indices = set(indices[:split_idx])

    train_sentences: list[list[str]] = []
    test_sentences: list[list[str]] = []
    for idx, block in enumerate(all_blocks):
        if idx in train_indices:
            train_sentences.extend(block)
        else:
            test_sentences.extend(block)

    return CorpusData(
        train_sentences=train_sentences,
        test_sentences=test_sentences,
        book_stats=book_stats,
    )

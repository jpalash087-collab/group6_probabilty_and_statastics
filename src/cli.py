"""Interactive CLI for next-word prediction and sentence generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from .corpus import load_corpus_from_dir
from .markov_model import MarkovLanguageModel
from .storage import NGramTrieStore, NestedHashMapStore, SQLiteNGramStore


def build_store(backend: str, train_sentences: list[list[str]]):
    if backend == "hashmap":
        store = NestedHashMapStore()
    elif backend == "trie":
        store = NGramTrieStore()
    elif backend == "sqlite":
        store = SQLiteNGramStore(":memory:")
    else:
        raise ValueError(f"Unknown backend: {backend}")
    store.fit(train_sentences)
    return store


def main() -> None:
    parser = argparse.ArgumentParser(description="Markov Chain Next-Word Predictor CLI")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent.parent / "data")
    parser.add_argument("--backend", choices=["hashmap", "trie", "sqlite"], default="trie")
    parser.add_argument("--order", type=int, choices=[1, 2, 3], default=3)
    parser.add_argument("--no-backoff", action="store_true", help="Disable trigram->bigram->unigram backoff")
    parser.add_argument("--context", type=str, default=None, help="Predict top-3 words after this text")
    parser.add_argument("--generate", type=int, default=0, help="Generate N sample sentences and exit")
    args = parser.parse_args()

    corpus = load_corpus_from_dir(args.data_dir)
    store = build_store(args.backend, corpus.train_sentences)
    model = MarkovLanguageModel(store, order=args.order, smoothing_k=0.01, backoff=not args.no_backoff)

    if args.context is not None:
        words = args.context.lower().split()
        preds = model.predict_top_k(words, k=3)
        print(f"Context: {words}")
        for idx, p in enumerate(preds, start=1):
            print(f"  {idx}. {p.word:<15s} (score={p.score:.4f}, order={p.source_order})")
        return

    if args.generate > 0:
        for i in range(args.generate):
            sent = model.generate_sentence(max_len=22, seed=42 + i)
            print(f"{i + 1}. {' '.join(sent)}.")
        return

    print(f"Loaded {args.backend} store ({store.vocab_size():,} vocab words). Type words for top-3 predictions, or 'quit'.")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line or line.lower() in {"quit", "exit"}:
            break
        words = line.lower().split()
        preds = model.predict_top_k(words, k=3)
        print("Top-3:", ", ".join(f"{p.word} ({p.score:.3f}, n={p.source_order})" for p in preds))


if __name__ == "__main__":
    main()

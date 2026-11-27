"""Storage backends for n-gram language models: Nested Hash Map, Prefix Trie, and SQLite DBMS."""

from __future__ import annotations

from collections import defaultdict
import heapq
from pathlib import Path
import sqlite3
from typing import Protocol, runtime_checkable

from .corpus import BOS, EOS


@runtime_checkable
class NGramStore(Protocol):
    """Common interface for n-gram count storage backends."""

    def fit(self, sentences: list[list[str]]) -> None: ...
    def vocab_size(self) -> int: ...
    def get_total_tokens(self) -> int: ...
    def get_unigram_count(self, word: str) -> int: ...
    def get_context_count(self, context: tuple[str, ...]) -> int: ...
    def get_ngram_count(self, context: tuple[str, ...], word: str) -> int: ...
    def get_next_word_counts(self, context: tuple[str, ...]) -> dict[str, int]: ...
    def top_k_next(self, context: tuple[str, ...], k: int = 3) -> list[tuple[str, int]]: ...
    def stats(self) -> dict[str, int]: ...


def iter_sentence_ngrams(sentences: list[list[str]]):
    """Yield (w_t2, w_t1, w_t) target transitions for each sentence."""
    for sent in sentences:
        if not sent:
            continue
        padded = [BOS, BOS, *sent, EOS]
        for i in range(2, len(padded)):
            yield padded[i - 2], padded[i - 1], padded[i]


def _top_k_from_counts(counts: dict[str, int], k: int) -> list[tuple[str, int]]:
    """Return top-k (word, count) sorted by descending count then ascending word."""
    if not counts or k <= 0:
        return []
    if len(counts) <= k * 4:
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    return heapq.nsmallest(k, counts.items(), key=lambda kv: (-kv[1], kv[0]))


class NestedHashMapStore:
    """In-memory nested hash map (Python dict) store for unigrams, bigrams, and trigrams."""

    def __init__(self) -> None:
        self.unigrams: dict[str, int] = defaultdict(int)
        self.bigrams: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.bigram_totals: dict[str, int] = defaultdict(int)
        self.trigrams: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.trigram_totals: dict[tuple[str, str], int] = defaultdict(int)
        self.total_tokens: int = 0

    def fit(self, sentences: list[list[str]]) -> None:
        self.unigrams.clear()
        self.bigrams.clear()
        self.bigram_totals.clear()
        self.trigrams.clear()
        self.trigram_totals.clear()
        self.total_tokens = 0

        for w2, w1, w in iter_sentence_ngrams(sentences):
            self.unigrams[w] += 1
            self.total_tokens += 1

            self.bigrams[w1][w] += 1
            self.bigram_totals[w1] += 1

            ctx2 = (w2, w1)
            self.trigrams[ctx2][w] += 1
            self.trigram_totals[ctx2] += 1

        # Freeze defaultdicts into plain dicts so lookups never mutate state.
        self.unigrams = dict(self.unigrams)
        self.bigrams = {k: dict(v) for k, v in self.bigrams.items()}
        self.bigram_totals = dict(self.bigram_totals)
        self.trigrams = {k: dict(v) for k, v in self.trigrams.items()}
        self.trigram_totals = dict(self.trigram_totals)

    def vocab_size(self) -> int:
        return len(self.unigrams)

    def get_total_tokens(self) -> int:
        return self.total_tokens

    def get_unigram_count(self, word: str) -> int:
        return self.unigrams.get(word, 0)

    def get_context_count(self, context: tuple[str, ...]) -> int:
        if len(context) == 0:
            return self.total_tokens
        if len(context) == 1:
            return self.bigram_totals.get(context[0], 0)
        if len(context) == 2:
            return self.trigram_totals.get((context[0], context[1]), 0)
        raise ValueError(f"Unsupported context length {len(context)}; expected 0, 1, or 2.")

    def get_ngram_count(self, context: tuple[str, ...], word: str) -> int:
        if len(context) == 0:
            return self.unigrams.get(word, 0)
        if len(context) == 1:
            return self.bigrams.get(context[0], {}).get(word, 0)
        if len(context) == 2:
            return self.trigrams.get((context[0], context[1]), {}).get(word, 0)
        raise ValueError(f"Unsupported context length {len(context)}; expected 0, 1, or 2.")

    def get_next_word_counts(self, context: tuple[str, ...]) -> dict[str, int]:
        if len(context) == 0:
            return self.unigrams
        if len(context) == 1:
            return self.bigrams.get(context[0], {})
        if len(context) == 2:
            return self.trigrams.get((context[0], context[1]), {})
        raise ValueError(f"Unsupported context length {len(context)}; expected 0, 1, or 2.")

    def top_k_next(self, context: tuple[str, ...], k: int = 3) -> list[tuple[str, int]]:
        return _top_k_from_counts(self.get_next_word_counts(context), k)

    def stats(self) -> dict[str, int]:
        return {
            "vocab_size": len(self.unigrams),
            "total_tokens": self.total_tokens,
            "unique_bigram_contexts": len(self.bigrams),
            "unique_bigrams": sum(len(v) for v in self.bigrams.values()),
            "unique_trigram_contexts": len(self.trigrams),
            "unique_trigrams": sum(len(v) for v in self.trigrams.values()),
        }


class TrieNode:
    """Single node in the word-level n-gram prefix trie."""

    __slots__ = ("children", "end_count", "child_end_total")

    def __init__(self) -> None:
        self.children: dict[str, TrieNode] = {}
        self.end_count: int = 0
        self.child_end_total: int = 0


class NGramTrieStore:
    """Unified word-level Prefix Trie storing unigrams (depth 1), bigrams (depth 2), and trigrams (depth 3)."""

    def __init__(self) -> None:
        self.root = TrieNode()
        self._node_count = 1
        self._vocab_size = 0
        self._unique_bigrams = 0
        self._unique_trigrams = 0

    def _insert(self, tokens: tuple[str, ...]) -> bool:
        """Insert an n-gram sequence and return True if its terminal count was newly created."""
        node = self.root
        for tok in tokens[:-1]:
            child = node.children.get(tok)
            if child is None:
                child = TrieNode()
                node.children[tok] = child
                self._node_count += 1
            node = child

        leaf_tok = tokens[-1]
        leaf = node.children.get(leaf_tok)
        is_new = False
        if leaf is None:
            leaf = TrieNode()
            node.children[leaf_tok] = leaf
            self._node_count += 1
            is_new = True
        elif leaf.end_count == 0:
            is_new = True

        leaf.end_count += 1
        node.child_end_total += 1
        return is_new

    def _traverse(self, context: tuple[str, ...]) -> TrieNode | None:
        node = self.root
        for tok in context:
            node = node.children.get(tok)
            if node is None:
                return None
        return node

    def fit(self, sentences: list[list[str]]) -> None:
        self.root = TrieNode()
        self._node_count = 1
        self._vocab_size = 0
        self._unique_bigrams = 0
        self._unique_trigrams = 0

        for w2, w1, w in iter_sentence_ngrams(sentences):
            if self._insert((w,)):
                self._vocab_size += 1
            if self._insert((w1, w)):
                self._unique_bigrams += 1
            if self._insert((w2, w1, w)):
                self._unique_trigrams += 1

    def vocab_size(self) -> int:
        return self._vocab_size

    def get_total_tokens(self) -> int:
        return self.root.child_end_total

    def get_unigram_count(self, word: str) -> int:
        child = self.root.children.get(word)
        return child.end_count if child is not None else 0

    def get_context_count(self, context: tuple[str, ...]) -> int:
        if len(context) > 2:
            raise ValueError(f"Unsupported context length {len(context)}; expected 0, 1, or 2.")
        node = self._traverse(context)
        return node.child_end_total if node is not None else 0

    def get_ngram_count(self, context: tuple[str, ...], word: str) -> int:
        if len(context) > 2:
            raise ValueError(f"Unsupported context length {len(context)}; expected 0, 1, or 2.")
        node = self._traverse(context)
        if node is None:
            return 0
        child = node.children.get(word)
        return child.end_count if child is not None else 0

    def get_next_word_counts(self, context: tuple[str, ...]) -> dict[str, int]:
        if len(context) > 2:
            raise ValueError(f"Unsupported context length {len(context)}; expected 0, 1, or 2.")
        node = self._traverse(context)
        if node is None:
            return {}
        return {tok: child.end_count for tok, child in node.children.items() if child.end_count > 0}

    def top_k_next(self, context: tuple[str, ...], k: int = 3) -> list[tuple[str, int]]:
        if len(context) > 2:
            raise ValueError(f"Unsupported context length {len(context)}; expected 0, 1, or 2.")
        node = self._traverse(context)
        if node is None or k <= 0:
            return []
        items = ((tok, child.end_count) for tok, child in node.children.items() if child.end_count > 0)
        return heapq.nsmallest(k, items, key=lambda kv: (-kv[1], kv[0]))

    def stats(self) -> dict[str, int]:
        return {
            "vocab_size": self._vocab_size,
            "total_tokens": self.root.child_end_total,
            "unique_bigrams": self._unique_bigrams,
            "unique_trigrams": self._unique_trigrams,
            "trie_nodes": self._node_count,
        }


class SQLiteNGramStore:
    """Relational DBMS store using normalized SQLite tables and covering/composite indexes."""

    def __init__(self, db_path: str | Path = ":memory:", create_indexes: bool = True) -> None:
        self.db_path = str(db_path)
        self.create_indexes = create_indexes
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA journal_mode = WAL;")
        self.conn.execute("PRAGMA synchronous = NORMAL;")
        self._vocab_size = 0
        self._total_tokens = 0
        self._create_schema()

    def _create_schema(self) -> None:
        self.conn.executescript(
            """
            DROP TABLE IF EXISTS trigrams;
            DROP TABLE IF EXISTS bigrams;
            DROP TABLE IF EXISTS vocab;
            DROP TABLE IF EXISTS meta;

            CREATE TABLE vocab (
                word_id INTEGER PRIMARY KEY,
                word TEXT NOT NULL UNIQUE,
                unigram_count INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE bigrams (
                w1_id INTEGER NOT NULL,
                w2_id INTEGER NOT NULL,
                count INTEGER NOT NULL,
                PRIMARY KEY (w1_id, w2_id)
            );

            CREATE TABLE trigrams (
                w1_id INTEGER NOT NULL,
                w2_id INTEGER NOT NULL,
                w3_id INTEGER NOT NULL,
                count INTEGER NOT NULL,
                PRIMARY KEY (w1_id, w2_id, w3_id)
            );

            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value INTEGER NOT NULL
            );
            """
        )

    def fit(self, sentences: list[list[str]]) -> None:
        # Aggregate counts first in Python, then bulk-load into SQLite inside one transaction.
        hash_store = NestedHashMapStore()
        hash_store.fit(sentences)
        self.load_from_hash_store(hash_store)

    def load_from_hash_store(self, hash_store: NestedHashMapStore) -> None:
        """Bulk-insert pre-aggregated n-gram counts into normalized relational tables."""
        self._create_schema()

        all_words = set(hash_store.unigrams.keys())
        all_words.add(BOS)
        for w1 in hash_store.bigrams:
            all_words.add(w1)
        for w2, w1 in hash_store.trigrams:
            all_words.add(w2)
            all_words.add(w1)

        word_to_id = {w: idx for idx, w in enumerate(sorted(all_words), start=1)}

        vocab_rows = [
            (word_to_id[w], w, hash_store.unigrams.get(w, 0))
            for w in sorted(all_words)
        ]
        bigram_rows = [
            (word_to_id[w1], word_to_id[w2], cnt)
            for w1, followers in hash_store.bigrams.items()
            for w2, cnt in followers.items()
        ]
        trigram_rows = [
            (word_to_id[w1], word_to_id[w2], word_to_id[w3], cnt)
            for (w1, w2), followers in hash_store.trigrams.items()
            for w3, cnt in followers.items()
        ]

        self._vocab_size = hash_store.vocab_size()
        self._total_tokens = hash_store.get_total_tokens()

        with self.conn:
            self.conn.executemany(
                "INSERT INTO vocab (word_id, word, unigram_count) VALUES (?, ?, ?)",
                vocab_rows,
            )
            self.conn.executemany(
                "INSERT INTO bigrams (w1_id, w2_id, count) VALUES (?, ?, ?)",
                bigram_rows,
            )
            self.conn.executemany(
                "INSERT INTO trigrams (w1_id, w2_id, w3_id, count) VALUES (?, ?, ?, ?)",
                trigram_rows,
            )
            self.conn.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                [("vocab_size", self._vocab_size), ("total_tokens", self._total_tokens)],
            )
            if self.create_indexes:
                self.conn.executescript(
                    """
                    CREATE INDEX idx_vocab_word ON vocab(word);
                    CREATE INDEX idx_vocab_count ON vocab(unigram_count DESC);
                    CREATE INDEX idx_bigrams_w1_count ON bigrams(w1_id, count DESC);
                    CREATE INDEX idx_trigrams_ctx_count ON trigrams(w1_id, w2_id, count DESC);
                    """
                )

    def vocab_size(self) -> int:
        return self._vocab_size

    def get_total_tokens(self) -> int:
        return self._total_tokens

    def get_unigram_count(self, word: str) -> int:
        row = self.conn.execute(
            "SELECT unigram_count FROM vocab WHERE word = ?",
            (word,),
        ).fetchone()
        return int(row[0]) if row else 0

    def get_context_count(self, context: tuple[str, ...]) -> int:
        if len(context) == 0:
            return self._total_tokens
        if len(context) == 1:
            row = self.conn.execute(
                """
                SELECT COALESCE(SUM(b.count), 0)
                FROM bigrams b
                JOIN vocab v1 ON b.w1_id = v1.word_id
                WHERE v1.word = ?
                """,
                (context[0],),
            ).fetchone()
            return int(row[0]) if row and row[0] is not None else 0
        if len(context) == 2:
            row = self.conn.execute(
                """
                SELECT COALESCE(SUM(t.count), 0)
                FROM trigrams t
                JOIN vocab v1 ON t.w1_id = v1.word_id
                JOIN vocab v2 ON t.w2_id = v2.word_id
                WHERE v1.word = ? AND v2.word = ?
                """,
                (context[0], context[1]),
            ).fetchone()
            return int(row[0]) if row and row[0] is not None else 0
        raise ValueError(f"Unsupported context length {len(context)}; expected 0, 1, or 2.")

    def get_ngram_count(self, context: tuple[str, ...], word: str) -> int:
        if len(context) == 0:
            return self.get_unigram_count(word)
        if len(context) == 1:
            row = self.conn.execute(
                """
                SELECT b.count
                FROM bigrams b
                JOIN vocab v1 ON b.w1_id = v1.word_id
                JOIN vocab v2 ON b.w2_id = v2.word_id
                WHERE v1.word = ? AND v2.word = ?
                """,
                (context[0], word),
            ).fetchone()
            return int(row[0]) if row else 0
        if len(context) == 2:
            row = self.conn.execute(
                """
                SELECT t.count
                FROM trigrams t
                JOIN vocab v1 ON t.w1_id = v1.word_id
                JOIN vocab v2 ON t.w2_id = v2.word_id
                JOIN vocab v3 ON t.w3_id = v3.word_id
                WHERE v1.word = ? AND v2.word = ? AND v3.word = ?
                """,
                (context[0], context[1], word),
            ).fetchone()
            return int(row[0]) if row else 0
        raise ValueError(f"Unsupported context length {len(context)}; expected 0, 1, or 2.")

    def get_next_word_counts(self, context: tuple[str, ...]) -> dict[str, int]:
        if len(context) == 0:
            rows = self.conn.execute(
                "SELECT word, unigram_count FROM vocab WHERE unigram_count > 0"
            ).fetchall()
            return {w: int(c) for w, c in rows}
        if len(context) == 1:
            rows = self.conn.execute(
                """
                SELECT v2.word, b.count
                FROM bigrams b
                JOIN vocab v1 ON b.w1_id = v1.word_id
                JOIN vocab v2 ON b.w2_id = v2.word_id
                WHERE v1.word = ?
                """,
                (context[0],),
            ).fetchall()
            return {w: int(c) for w, c in rows}
        if len(context) == 2:
            rows = self.conn.execute(
                """
                SELECT v3.word, t.count
                FROM trigrams t
                JOIN vocab v1 ON t.w1_id = v1.word_id
                JOIN vocab v2 ON t.w2_id = v2.word_id
                JOIN vocab v3 ON t.w3_id = v3.word_id
                WHERE v1.word = ? AND v2.word = ?
                """,
                (context[0], context[1]),
            ).fetchall()
            return {w: int(c) for w, c in rows}
        raise ValueError(f"Unsupported context length {len(context)}; expected 0, 1, or 2.")

    def top_k_next(self, context: tuple[str, ...], k: int = 3) -> list[tuple[str, int]]:
        if k <= 0:
            return []
        if len(context) == 0:
            rows = self.conn.execute(
                """
                SELECT word, unigram_count
                FROM vocab
                WHERE unigram_count > 0
                ORDER BY unigram_count DESC, word ASC
                LIMIT ?
                """,
                (k,),
            ).fetchall()
            return [(w, int(c)) for w, c in rows]
        if len(context) == 1:
            rows = self.conn.execute(
                """
                SELECT v2.word, b.count
                FROM bigrams b
                JOIN vocab v1 ON b.w1_id = v1.word_id
                JOIN vocab v2 ON b.w2_id = v2.word_id
                WHERE v1.word = ?
                ORDER BY b.count DESC, v2.word ASC
                LIMIT ?
                """,
                (context[0], k),
            ).fetchall()
            return [(w, int(c)) for w, c in rows]
        if len(context) == 2:
            rows = self.conn.execute(
                """
                SELECT v3.word, t.count
                FROM trigrams t
                JOIN vocab v1 ON t.w1_id = v1.word_id
                JOIN vocab v2 ON t.w2_id = v2.word_id
                JOIN vocab v3 ON t.w3_id = v3.word_id
                WHERE v1.word = ? AND v2.word = ?
                ORDER BY t.count DESC, v3.word ASC
                LIMIT ?
                """,
                (context[0], context[1], k),
            ).fetchall()
            return [(w, int(c)) for w, c in rows]
        raise ValueError(f"Unsupported context length {len(context)}; expected 0, 1, or 2.")

    def stats(self) -> dict[str, int]:
        n_bi = self.conn.execute("SELECT COUNT(*) FROM bigrams").fetchone()[0]
        n_tri = self.conn.execute("SELECT COUNT(*) FROM trigrams").fetchone()[0]
        return {
            "vocab_size": self._vocab_size,
            "total_tokens": self._total_tokens,
            "unique_bigrams": int(n_bi),
            "unique_trigrams": int(n_tri),
        }

    def close(self) -> None:
        self.conn.close()

"""Unit tests for corpus processing, storage parity (HashMap/Trie/SQLite), Markov stats, and backoff."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.corpus import BOS, EOS, strip_gutenberg_boilerplate, tokenize_sentences
from src.markov_model import MarkovLanguageModel, build_transition_matrix
from src.storage import NGramTrieStore, NestedHashMapStore, SQLiteNGramStore

SAMPLE_SENTENCES = [
    ["the", "cat", "sat", "on", "the", "mat"],
    ["the", "cat", "ate", "the", "fish"],
    ["the", "dog", "sat", "on", "the", "rug"],
    ["a", "bird", "flew", "over", "the", "mat"],
]


def test_strip_gutenberg_and_tokenize():
    raw = (
        "Header junk *** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        "Mr. Darcy walked slowly. Did he see Elizabeth? Yes!\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK TEST *** Footer junk"
    )
    cleaned = strip_gutenberg_boilerplate(raw)
    assert "Header junk" not in cleaned
    assert "Footer junk" not in cleaned
    sents = tokenize_sentences(raw, min_sentence_len=1)
    assert sents[0] == ["mr", "darcy", "walked", "slowly"]
    assert sents[1] == ["did", "he", "see", "elizabeth"]
    assert sents[2] == ["yes"]


def test_storage_backends_exact_parity():
    hash_store = NestedHashMapStore()
    trie_store = NGramTrieStore()
    sql_store = SQLiteNGramStore(":memory:")

    for store in (hash_store, trie_store, sql_store):
        store.fit(SAMPLE_SENTENCES)

    assert hash_store.vocab_size() == trie_store.vocab_size() == sql_store.vocab_size()
    assert hash_store.get_total_tokens() == trie_store.get_total_tokens() == sql_store.get_total_tokens()

    contexts = [(), (BOS,), (BOS, BOS), ("the",), ("the", "cat"), ("sat", "on"), ("unseen",), ("no", "such")]
    for ctx in contexts:
        assert hash_store.get_context_count(ctx) == trie_store.get_context_count(ctx) == sql_store.get_context_count(ctx)
        assert hash_store.get_next_word_counts(ctx) == trie_store.get_next_word_counts(ctx) == sql_store.get_next_word_counts(ctx)
        assert hash_store.top_k_next(ctx, k=3) == trie_store.top_k_next(ctx, k=3) == sql_store.top_k_next(ctx, k=3)

    # BOS must never appear as a predicted next token for (BOS,) context
    assert BOS not in trie_store.get_next_word_counts((BOS,))
    assert hash_store.get_ngram_count(("the", "cat"), "sat") == 1
    assert trie_store.get_ngram_count(("the", "cat"), "sat") == 1
    assert sql_store.get_ngram_count(("the", "cat"), "sat") == 1
    sql_store.close()


def test_mle_and_add_k_smoothing_probability_distribution():
    store = NGramTrieStore()
    store.fit(SAMPLE_SENTENCES)

    mle_bi = MarkovLanguageModel(store, order=2, smoothing_k=0.0, backoff=False)
    # "cat" appeared twice: once followed by "sat", once by "ate"
    assert math.isclose(mle_bi.conditional_probability(("cat",), "sat"), 0.5)
    assert math.isclose(mle_bi.conditional_probability(("cat",), "ate"), 0.5)
    assert mle_bi.conditional_probability(("cat",), "dog") == 0.0

    # Add-1 Laplace smoothing sums to 1.0 over known vocab + 1 unseen slot
    laplace_bi = MarkovLanguageModel(store, order=2, smoothing_k=1.0, backoff=False)
    known_words = list(store.get_next_word_counts(()).keys())
    prob_sum = sum(laplace_bi.probability(("cat",), w) for w in known_words) + laplace_bi.probability(("cat",), "<oov_word>")
    assert math.isclose(prob_sum, 1.0, rel_tol=1e-9)
    assert laplace_bi.probability(("unseen",), "the") > 0.0


def test_transition_matrix_is_row_stochastic():
    store = NestedHashMapStore()
    store.fit(SAMPLE_SENTENCES)
    labels, mat = build_transition_matrix(store, top_n=6, smoothing_k=0.0)
    assert mat.shape == (len(labels), len(labels))
    assert np.all(mat >= 0.0)
    assert np.allclose(mat.sum(axis=1), 1.0)


def test_backoff_trigram_to_bigram_to_unigram():
    store = NestedHashMapStore()
    store.fit(SAMPLE_SENTENCES)

    no_bo = MarkovLanguageModel(store, order=3, smoothing_k=0.0, backoff=False)
    with_bo = MarkovLanguageModel(store, order=3, smoothing_k=0.01, backoff=True)

    # ("unknown", "cat") never seen as trigram, so non-backoff returns [] while backoff falls back to ("cat",)
    assert no_bo.predict_top_k(("unknown", "cat"), k=3) == []
    preds = with_bo.predict_top_k(("unknown", "cat"), k=3)
    assert len(preds) == 3
    assert {p.word for p in preds[:2]} == {"ate", "sat"}
    assert preds[0].source_order == 2
    assert preds[2].source_order == 1

    # ("totally", "unseen") falls all the way back to unigram (order 1)
    unigram_preds = with_bo.predict_top_k(("totally", "unseen"), k=3)
    assert len(unigram_preds) == 3
    assert all(p.source_order == 1 for p in unigram_preds)


def test_evaluate_and_generate():
    store = NestedHashMapStore()
    store.fit(SAMPLE_SENTENCES)

    mle = MarkovLanguageModel(store, order=3, smoothing_k=0.0, backoff=False)
    bo = MarkovLanguageModel(store, order=3, smoothing_k=0.05, backoff=True)

    held_out = [["the", "cat", "sat", "on", "a", "rug"]]
    res_mle = mle.evaluate(held_out)
    res_bo = bo.evaluate(held_out)

    assert math.isinf(res_mle.perplexity)
    assert math.isfinite(res_bo.perplexity) and res_bo.perplexity > 1.0
    assert 0.0 <= res_bo.top3_accuracy <= 1.0

    generated = bo.generate_sentence(seed_words=["the", "cat"], max_len=10, seed=7)
    assert generated[:2] == ["the", "cat"]
    assert len(generated) >= 3

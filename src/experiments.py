"""Run statistical, sparsity, and DBMS-vs-DSA speed experiments and generate charts."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import random
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .corpus import BOS, load_corpus_from_dir
from .markov_model import MarkovLanguageModel, build_transition_matrix
from .storage import NGramTrieStore, NestedHashMapStore, SQLiteNGramStore


def _latency_summary(times_sec: list[float]) -> dict[str, float]:
    us = sorted(t * 1e6 for t in times_sec)
    n = len(us)
    total_s = sum(times_sec)
    return {
        "n_queries": n,
        "mean_us": statistics.mean(us),
        "median_us": statistics.median(us),
        "p95_us": us[min(n - 1, int(0.95 * n))],
        "p99_us": us[min(n - 1, int(0.99 * n))],
        "qps": n / total_s if total_s > 0 else 0.0,
    }


def benchmark_storage_backends(
    train_sentences: list[list[str]],
    test_sentences: list[list[str]],
    db_dir: Path,
    n_queries: int = 5000,
    unindexed_queries: int = 200,
) -> dict[str, dict]:
    """Compare build time, footprint, and top-3 query latency across HashMap, Trie, and SQLite."""
    db_dir.mkdir(parents=True, exist_ok=True)
    disk_db_path = db_dir / "ngrams_indexed.db"
    unindexed_db_path = db_dir / "ngrams_unindexed.db"

    results: dict[str, dict] = {}

    # 1. Nested Hash Map
    t0 = time.perf_counter()
    hash_store = NestedHashMapStore()
    hash_store.fit(train_sentences)
    hash_build_s = time.perf_counter() - t0

    # 2. Prefix Trie
    t0 = time.perf_counter()
    trie_store = NGramTrieStore()
    trie_store.fit(train_sentences)
    trie_build_s = time.perf_counter() - t0

    # 3. SQLite (:memory:, indexed)
    t0 = time.perf_counter()
    sqlite_mem = SQLiteNGramStore(":memory:", create_indexes=True)
    sqlite_mem.fit(train_sentences)
    sqlite_mem_build_s = time.perf_counter() - t0

    # 4. SQLite (on-disk, indexed)
    t0 = time.perf_counter()
    sqlite_disk = SQLiteNGramStore(disk_db_path, create_indexes=True)
    sqlite_disk.fit(train_sentences)
    sqlite_disk_build_s = time.perf_counter() - t0

    # 5. SQLite (on-disk, unindexed - demonstrates why B-tree indexes matter in DBMS)
    t0 = time.perf_counter()
    sqlite_unindexed = SQLiteNGramStore(unindexed_db_path, create_indexes=False)
    sqlite_unindexed.fit(train_sentences)
    sqlite_unindexed_build_s = time.perf_counter() - t0

    # Sample mixed bigram and trigram contexts (and observed target words) from test sentences.
    candidate_contexts: list[tuple[str, ...]] = []
    candidate_ngrams: list[tuple[tuple[str, ...], str]] = []
    for sent in test_sentences:
        padded = [BOS, BOS, *sent]
        for i in range(2, len(padded)):
            candidate_contexts.append((padded[i - 1],))
            candidate_contexts.append((padded[i - 2], padded[i - 1]))
            candidate_ngrams.append(((padded[i - 1],), padded[i]))
            candidate_ngrams.append(((padded[i - 2], padded[i - 1]), padded[i]))
    rng = random.Random(42)
    queries = rng.choices(candidate_contexts, k=n_queries)
    point_queries = rng.choices(candidate_ngrams, k=n_queries)

    # Verify exact parity across stores on first 200 queries.
    for q in queries[:200]:
        ref = hash_store.top_k_next(q, k=3)
        assert trie_store.top_k_next(q, k=3) == ref, f"Trie mismatch for {q}"
        assert sqlite_mem.top_k_next(q, k=3) == ref, f"SQLite-mem mismatch for {q}"
        assert sqlite_disk.top_k_next(q, k=3) == ref, f"SQLite-disk mismatch for {q}"

    def _bench(
        label: str,
        store,
        q_list: list[tuple[str, ...]],
        pq_list: list[tuple[tuple[str, ...], str]],
        build_s: float,
        extra: dict,
    ) -> None:
        # Warmup
        for q in q_list[:50]:
            store.top_k_next(q, k=3)
        latencies: list[float] = []
        for q in q_list:
            start = time.perf_counter()
            store.top_k_next(q, k=3)
            latencies.append(time.perf_counter() - start)
        summary = _latency_summary(latencies)

        pt_latencies: list[float] = []
        for ctx, w in pq_list:
            start = time.perf_counter()
            store.get_ngram_count(ctx, w)
            pt_latencies.append(time.perf_counter() - start)
        pt_summary = _latency_summary(pt_latencies)
        summary["point_lookup_mean_us"] = pt_summary["mean_us"]
        summary["point_lookup_median_us"] = pt_summary["median_us"]
        summary["point_lookup_qps"] = pt_summary["qps"]

        summary["build_time_s"] = build_s
        summary.update(extra)
        results[label] = summary

    _bench("Nested HashMap (dict)", hash_store, queries, point_queries, hash_build_s, {"stats": hash_store.stats()})
    _bench("Prefix Trie", trie_store, queries, point_queries, trie_build_s, {"stats": trie_store.stats()})
    _bench(
        "SQLite (:memory:, indexed)",
        sqlite_mem,
        queries,
        point_queries,
        sqlite_mem_build_s,
        {"stats": sqlite_mem.stats()},
    )
    _bench(
        "SQLite (on-disk, indexed)",
        sqlite_disk,
        queries,
        point_queries,
        sqlite_disk_build_s,
        {"db_size_mb": disk_db_path.stat().st_size / (1024 * 1024), "stats": sqlite_disk.stats()},
    )
    _bench(
        "SQLite (on-disk, NO index)",
        sqlite_unindexed,
        queries[:unindexed_queries],
        point_queries[:unindexed_queries],
        sqlite_unindexed_build_s,
        {"db_size_mb": unindexed_db_path.stat().st_size / (1024 * 1024)},
    )

    sqlite_mem.close()
    sqlite_disk.close()
    sqlite_unindexed.close()
    return results


def plot_results(exp_data: dict, results_dir: Path) -> None:
    """Create publication-style matplotlib figures summarizing all experiments."""
    results_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Accuracy vs Corpus Size & Model Order
    curve = exp_data["learning_curve"]
    fracs = [row["fraction"] * 100 for row in curve]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    series = [
        ("unigram", "Unigram (order 1)", "#64748b", "--", "o"),
        ("bigram", "Bigram (order 2, MLE)", "#2563eb", "-", "s"),
        ("trigram", "Trigram (order 3, MLE)", "#dc2626", "-", "^"),
        ("backoff", "Trigram→Bigram→Unigram Backoff", "#16a34a", "-", "D"),
    ]
    for key, label, color, ls, marker in series:
        ax1.plot(
            fracs,
            [row[key]["top3_accuracy"] * 100 for row in curve],
            label=label,
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=2,
        )
    ax1.set_title("Top-3 Next-Word Accuracy vs. Training Corpus Size")
    ax1.set_xlabel("Training Corpus Used (%)")
    ax1.set_ylabel("Held-Out Top-3 Accuracy (%)")
    ax1.legend(loc="lower right", fontsize=9)

    for key, label, color, ls, marker in series[1:]:
        ax2.plot(
            fracs,
            [row[key]["context_hit_rate"] * 100 for row in curve],
            label=label,
            color=color,
            linestyle=ls,
            marker=marker,
            linewidth=2,
        )
    ax2.set_title("Context Coverage (Non-Zero History Rate) vs. Corpus Size")
    ax2.set_xlabel("Training Corpus Used (%)")
    ax2.set_ylabel("Held-Out Context Hit Rate (%)")
    ax2.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(results_dir / "accuracy_vs_order_and_size.png", dpi=160)
    plt.close(fig)

    # 2. Sparsity & Smoothing Perplexity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    sparsity_rows = curve
    ax1.plot(
        fracs,
        [(1.0 - row["bigram"]["ngram_hit_rate"]) * 100 for row in sparsity_rows],
        label="Unseen Bigram Transitions (%)",
        color="#2563eb",
        marker="s",
        linewidth=2,
    )
    ax1.plot(
        fracs,
        [(1.0 - row["trigram"]["ngram_hit_rate"]) * 100 for row in sparsity_rows],
        label="Unseen Trigram Transitions (%)",
        color="#dc2626",
        marker="^",
        linewidth=2,
    )
    ax1.set_title("Empirical Sparsity on Held-Out Text vs. Corpus Size")
    ax1.set_xlabel("Training Corpus Used (%)")
    ax1.set_ylabel("Unseen Test N-Grams (%)")
    ax1.legend(loc="upper right", fontsize=9)

    smooth_sweep = exp_data["smoothing_sweep"]
    ks = [r["k"] for r in smooth_sweep if r["k"] > 0]
    for ord_key, label, color, marker in [
        ("order_1", "Unigram + Add-k", "#64748b", "o"),
        ("order_2", "Bigram + Add-k", "#2563eb", "s"),
        ("order_3", "Trigram + Add-k", "#dc2626", "^"),
        ("backoff_3", "Backoff (3→2→1) + Add-k", "#16a34a", "D"),
    ]:
        ppls = [r[ord_key]["perplexity"] for r in smooth_sweep if r["k"] > 0]
        ax2.plot(ks, ppls, label=label, color=color, marker=marker, linewidth=2)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title("Held-Out Perplexity vs. Add-k Smoothing")
    ax2.set_xlabel("Smoothing Parameter k (log scale)")
    ax2.set_ylabel("Perplexity (log scale, lower is better)")
    ax2.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    fig.savefig(results_dir / "sparsity_and_perplexity.png", dpi=160)
    plt.close(fig)

    # 3. Storage Backend Query Latency Benchmark
    bench = exp_data["storage_benchmark"]
    labels = list(bench.keys())
    means = [bench[k]["mean_us"] for k in labels]
    medians = [bench[k]["median_us"] for k in labels]
    p95s = [bench[k]["p95_us"] for k in labels]
    pt_means = [bench[k]["point_lookup_mean_us"] for k in labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(labels))
    width = 0.27
    b_med = ax1.bar(x - width, medians, width, label="Median (µs)", color="#16a34a")
    b_mean = ax1.bar(x, means, width, label="Mean (µs)", color="#2563eb")
    b_p95 = ax1.bar(x + width, p95s, width, label="P95 (µs)", color="#f59e0b")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.set_ylabel("Query Latency in µs (log scale)")
    ax1.set_title("Top-3 Next-Word Ranking Query Latency")
    ax1.legend(fontsize=8.5)
    for bar in list(b_med) + list(b_p95):
        h = bar.get_height()
        ax1.annotate(
            f"{h:.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    b_pt = ax2.bar(x, pt_means, 0.5, color="#7c3aed", label="Mean Point Lookup (µs)")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right")
    ax2.set_ylabel("Point Lookup Latency in µs (log scale)")
    ax2.set_title("Exact N-Gram Count Lookup C(context, word)")
    ax2.legend(fontsize=8.5)
    for bar in b_pt:
        h = bar.get_height()
        ax2.annotate(
            f"{h:.2f}" if h < 10 else f"{h:.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(results_dir / "storage_benchmark.png", dpi=160)
    plt.close(fig)

    # 4. Bigram Transition Matrix Heatmap
    tm = exp_data["transition_matrix"]
    mat = np.array(tm["matrix"])
    tm_labels = tm["labels"]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(len(tm_labels)))
    ax.set_yticks(np.arange(len(tm_labels)))
    ax.set_xticklabels(tm_labels, rotation=45, ha="right")
    ax.set_yticklabels(tm_labels)
    ax.set_xlabel("Next Word w_t")
    ax.set_ylabel("Current Word w_{t-1}")
    ax.set_title("Bigram Markov Transition Matrix P(w_t | w_{t-1}) (Top Vocabulary)")
    fig.colorbar(im, ax=ax, label="Transition Probability")
    for i in range(len(tm_labels)):
        for j in range(len(tm_labels)):
            val = mat[i, j]
            if val >= 0.02:
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color="white" if val > 0.35 else "black",
                    fontsize=7.5,
                )
    fig.tight_layout()
    fig.savefig(results_dir / "transition_matrix.png", dpi=160)
    plt.close(fig)


def run_all_experiments(base_dir: Path | None = None) -> dict:
    """Execute the full experimental suite and write JSON + PNG artifacts."""
    if base_dir is None:
        base_dir = Path(__file__).resolve().parent.parent
    data_dir = base_dir / "data"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    corpus = load_corpus_from_dir(data_dir, train_ratio=0.85, block_size=20, seed=42)
    train_sents = corpus.train_sentences
    test_sents = corpus.test_sentences

    print(f"Loaded {len(corpus.book_stats)} books:")
    for book, st in corpus.book_stats.items():
        print(f"  - {book}: {st['sentences']:,} sentences, {st['tokens']:,} tokens")
    print(f"Train sentences: {len(train_sents):,} | Test sentences: {len(test_sents):,}")

    # Full-corpus store for order comparison, smoothing sweep, transition matrix, and sample sentences
    full_store = NestedHashMapStore()
    full_store.fit(train_sents)
    full_stats = full_store.stats()
    v = full_stats["vocab_size"]
    bigram_sparsity = 1.0 - (full_stats["unique_bigrams"] / (v * v))
    trigram_sparsity = 1.0 - (full_stats["unique_trigrams"] / (v * v * v))

    # Order comparison on full training set
    models_summary = {}
    configs = [
        ("unigram_mle", 1, 0.0, False),
        ("unigram_laplace", 1, 1.0, False),
        ("bigram_mle", 2, 0.0, False),
        ("bigram_add0.01", 2, 0.01, False),
        ("bigram_laplace", 2, 1.0, False),
        ("trigram_mle", 3, 0.0, False),
        ("trigram_add0.01", 3, 0.01, False),
        ("trigram_laplace", 3, 1.0, False),
        ("backoff_2_to_1", 2, 0.01, True),
        ("backoff_3_to_2_to_1", 3, 0.01, True),
    ]
    for name, order, k_val, use_backoff in configs:
        model = MarkovLanguageModel(full_store, order=order, smoothing_k=k_val, backoff=use_backoff)
        res = model.evaluate(test_sents)
        models_summary[name] = asdict(res)
        print(
            f"[{name:20s}] top1={res.top1_accuracy*100:5.2f}%  "
            f"top3={res.top3_accuracy*100:5.2f}%  "
            f"ctx_hit={res.context_hit_rate*100:5.2f}%  "
            f"ppl={res.perplexity if not np.isinf(res.perplexity) else 'inf'}"
        )

    # Smoothing sweep
    smoothing_sweep = []
    for k_val in [0.0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
        row = {"k": k_val}
        for order, use_bo, label in [(1, False, "order_1"), (2, False, "order_2"), (3, False, "order_3"), (3, True, "backoff_3")]:
            m = MarkovLanguageModel(full_store, order=order, smoothing_k=k_val, backoff=use_bo)
            res = m.evaluate(test_sents)
            row[label] = {
                "top3_accuracy": res.top3_accuracy,
                "perplexity": None if np.isinf(res.perplexity) else res.perplexity,
            }
        smoothing_sweep.append(row)

    # Learning curve: corpus size vs model order
    rng = random.Random(42)
    shuffled_train = list(train_sents)
    rng.shuffle(shuffled_train)

    learning_curve = []
    for frac in [0.05, 0.10, 0.25, 0.50, 0.75, 1.00]:
        n_sub = max(1, int(len(shuffled_train) * frac))
        sub_sents = shuffled_train[:n_sub]
        sub_store = NestedHashMapStore()
        sub_store.fit(sub_sents)

        lc_row: dict = {
            "fraction": frac,
            "train_sentences": n_sub,
            "stats": sub_store.stats(),
        }
        for key, order, k_val, use_bo in [
            ("unigram", 1, 0.01, False),
            ("bigram", 2, 0.01, False),
            ("trigram", 3, 0.01, False),
            ("backoff", 3, 0.01, True),
        ]:
            m = MarkovLanguageModel(sub_store, order=order, smoothing_k=k_val, backoff=use_bo)
            lc_row[key] = asdict(m.evaluate(test_sents))
            if lc_row[key]["perplexity"] == float("inf"):
                lc_row[key]["perplexity"] = None
        learning_curve.append(lc_row)
        print(
            f"[frac={frac*100:5.1f}%] V={sub_store.vocab_size():6d} | "
            f"bi={lc_row['bigram']['top3_accuracy']*100:5.2f}% "
            f"tri={lc_row['trigram']['top3_accuracy']*100:5.2f}% "
            f"backoff={lc_row['backoff']['top3_accuracy']*100:5.2f}%"
        )

    # Transition matrix & row-sum verification
    tm_labels, tm_matrix = build_transition_matrix(full_store, top_n=12, smoothing_k=0.0)
    max_row_err = float(np.max(np.abs(tm_matrix.sum(axis=1) - 1.0)))

    # Sample top-3 predictions and generated sentences
    backoff_model = MarkovLanguageModel(full_store, order=3, smoothing_k=0.01, backoff=True)
    bigram_model = MarkovLanguageModel(full_store, order=2, smoothing_k=0.01, backoff=False)

    sample_prompts = [
        ["it", "is", "a"],
        ["mr", "darcy"],
        ["sherlock", "holmes"],
        ["the", "white", "whale"],
        ["she", "said"],
        ["quantum", "toaster"],  # Completely unseen context to showcase backoff!
    ]
    sample_predictions = []
    for prompt in sample_prompts:
        preds = backoff_model.predict_top_k(prompt, k=3)
        sample_predictions.append(
            {
                "context": prompt,
                "predictions": [asdict(p) for p in preds],
            }
        )

    generated_sentences = {
        "bigram_samples": [
            " ".join(bigram_model.generate_sentence(seed_words=seed_w, max_len=20, seed=100 + idx))
            for idx, seed_w in enumerate([["the"], ["she"], ["call", "me"], ["it", "was"]])
        ],
        "trigram_backoff_samples": [
            " ".join(backoff_model.generate_sentence(seed_words=seed_w, max_len=22, seed=200 + idx))
            for idx, seed_w in enumerate([["it", "is"], ["mr", "holmes"], ["the", "great"], ["alice", "was"]])
        ],
    }

    # DBMS vs DSA benchmark
    storage_bench = benchmark_storage_backends(
        train_sentences=train_sents,
        test_sentences=test_sents,
        db_dir=results_dir,
        n_queries=5000,
        unindexed_queries=200,
    )

    exp_data = {
        "book_stats": corpus.book_stats,
        "split": {
            "train_sentences": len(train_sents),
            "test_sentences": len(test_sents),
        },
        "full_store_stats": full_stats,
        "theoretical_sparsity": {
            "vocab_size": v,
            "possible_bigrams": v * v,
            "observed_bigrams": full_stats["unique_bigrams"],
            "bigram_matrix_sparsity": bigram_sparsity,
            "possible_trigrams": v * v * v,
            "observed_trigrams": full_stats["unique_trigrams"],
            "trigram_tensor_sparsity": trigram_sparsity,
        },
        "models_summary": {
            k: {**val, "perplexity": None if np.isinf(val["perplexity"]) else val["perplexity"]}
            for k, val in models_summary.items()
        },
        "smoothing_sweep": smoothing_sweep,
        "learning_curve": learning_curve,
        "transition_matrix": {
            "labels": tm_labels,
            "matrix": tm_matrix.tolist(),
            "max_row_sum_error": max_row_err,
        },
        "sample_predictions": sample_predictions,
        "generated_sentences": generated_sentences,
        "storage_benchmark": storage_bench,
    }

    (results_dir / "experiment_results.json").write_text(json.dumps(exp_data, indent=2), encoding="utf-8")
    plot_results(exp_data, results_dir)
    print(f"\nAll results and plots written to {results_dir}")
    return exp_data


if __name__ == "__main__":
    run_all_experiments()

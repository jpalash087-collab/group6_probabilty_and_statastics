"""Markov chain n-gram language model with MLE, Add-k smoothing, Stupid/Interpolated Backoff, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import numpy as np

from .corpus import BOS, EOS
from .storage import NGramStore


@dataclass(frozen=True)
class Prediction:
    """Single next-word suggestion with score and source order."""

    word: str
    score: float
    source_order: int


@dataclass(frozen=True)
class EvaluationResult:
    """Held-out evaluation metrics for a Markov language model."""

    order: int
    smoothing_k: float
    backoff: bool
    total_predictions: int
    top1_accuracy: float
    top3_accuracy: float
    perplexity: float
    context_hit_rate: float
    ngram_hit_rate: float


class MarkovLanguageModel:
    """N-gram Markov language model supporting unigrams (1), bigrams (2), and trigrams (3)."""

    def __init__(
        self,
        store: NGramStore,
        order: int = 3,
        smoothing_k: float = 0.0,
        backoff: bool = False,
        backoff_alpha: float = 0.4,
    ) -> None:
        if order not in (1, 2, 3):
            raise ValueError(f"order must be 1, 2, or 3; got {order}")
        if smoothing_k < 0:
            raise ValueError(f"smoothing_k must be >= 0; got {smoothing_k}")

        self.store = store
        self.order = order
        self.smoothing_k = smoothing_k
        self.backoff = backoff
        self.backoff_alpha = backoff_alpha

    def _effective_context(self, context: tuple[str, ...] | list[str], order: int | None = None) -> tuple[str, ...]:
        ord_val = self.order if order is None else order
        need = ord_val - 1
        if need == 0:
            return ()
        ctx = tuple(context)
        if len(ctx) >= need:
            return ctx[-need:]
        return (BOS,) * (need - len(ctx)) + ctx

    def conditional_probability(
        self,
        context: tuple[str, ...] | list[str],
        word: str,
        order: int | None = None,
        smoothing_k: float | None = None,
    ) -> float:
        """Compute P(word | context) using MLE (k=0) or Add-k smoothing (k>0) at a fixed order."""
        ord_val = self.order if order is None else order
        k = self.smoothing_k if smoothing_k is None else smoothing_k
        ctx = self._effective_context(context, ord_val)

        ctx_count = self.store.get_context_count(ctx)
        joint_count = self.store.get_ngram_count(ctx, word)

        if k == 0.0:
            if ctx_count == 0:
                return 0.0
            return joint_count / ctx_count

        # Reserve +1 vocabulary slot for unseen/OOV words so probability mass sums to 1.
        vocab_with_unk = self.store.vocab_size() + 1
        return (joint_count + k) / (ctx_count + k * vocab_with_unk)

    def probability(self, context: tuple[str, ...] | list[str], word: str) -> float:
        """Return a valid normalized probability P(word | context), with adaptive backoff if enabled."""
        if not self.backoff or self.order == 1:
            return self.conditional_probability(context, word, order=self.order, smoothing_k=self.smoothing_k)

        # Normalized adaptive interpolation backoff: uses higher order when context is observed,
        # falling back cleanly to lower orders without dropping unseen contexts to uniform noise.
        k_base = self.smoothing_k if self.smoothing_k > 0 else 1e-3
        p1 = self.conditional_probability(context, word, order=1, smoothing_k=k_base)

        ctx2 = self._effective_context(context, order=2)
        c2 = self.store.get_context_count(ctx2)
        p2 = self.conditional_probability(ctx2, word, order=2, smoothing_k=k_base) if c2 > 0 else p1

        if self.order == 2:
            if c2 > 0:
                return 0.8 * p2 + 0.2 * p1
            return p1

        ctx3 = self._effective_context(context, order=3)
        c3 = self.store.get_context_count(ctx3)
        if c3 > 0:
            p3 = self.conditional_probability(ctx3, word, order=3, smoothing_k=k_base)
            return 0.65 * p3 + 0.25 * p2 + 0.10 * p1
        if c2 > 0:
            return 0.75 * p2 + 0.25 * p1
        return p1

    def stupid_backoff_score(self, context: tuple[str, ...] | list[str], word: str) -> tuple[float, int]:
        """Compute Stupid Backoff score (Brants et al.) and the order that matched."""
        for ord_val in range(self.order, 0, -1):
            ctx = self._effective_context(context, order=ord_val)
            ctx_count = self.store.get_context_count(ctx)
            if ctx_count > 0:
                joint_count = self.store.get_ngram_count(ctx, word)
                if joint_count > 0:
                    weight = self.backoff_alpha ** (self.order - ord_val)
                    return weight * (joint_count / ctx_count), ord_val

        # Unseen word fallback
        vocab_with_unk = self.store.vocab_size() + 1
        total = self.store.get_total_tokens()
        weight = self.backoff_alpha ** (self.order - 1)
        return weight / max(total + vocab_with_unk, 1), 1

    def predict_top_k(
        self,
        context: tuple[str, ...] | list[str],
        k: int = 3,
        allow_eos: bool = False,
        _top_k_cache: dict[tuple[str, ...], list[tuple[str, int]]] | None = None,
    ) -> list[Prediction]:
        """Suggest the top-k next words for a given context."""
        if k <= 0:
            return []

        def _cached_top_k(ctx: tuple[str, ...], limit: int) -> list[tuple[str, int]]:
            if _top_k_cache is None:
                return self.store.top_k_next(ctx, k=limit)
            cached = _top_k_cache.get(ctx)
            if cached is None or len(cached) < limit:
                cached = self.store.top_k_next(ctx, k=max(limit, k + 5))
                _top_k_cache[ctx] = cached
            return cached[:limit]

        fetch_k = k + 1 if not allow_eos else k
        if not self.backoff:
            ctx = self._effective_context(context, order=self.order)
            ctx_count = self.store.get_context_count(ctx)
            if ctx_count == 0:
                return []
            raw_top = _cached_top_k(ctx, fetch_k)
            results: list[Prediction] = []
            for word, count in raw_top:
                if not allow_eos and word == EOS:
                    continue
                prob = self.conditional_probability(ctx, word, order=self.order, smoothing_k=self.smoothing_k)
                results.append(Prediction(word=word, score=prob, source_order=self.order))
                if len(results) == k:
                    break
            return results

        # Stupid Backoff: fill from highest order first, backing off to lower orders if fewer than k candidates.
        results = []
        seen: set[str] = set()
        for ord_val in range(self.order, 0, -1):
            ctx = self._effective_context(context, order=ord_val)
            ctx_count = self.store.get_context_count(ctx)
            if ctx_count == 0:
                continue
            weight = self.backoff_alpha ** (self.order - ord_val)
            # Fetch extra candidates in case some were already picked or are <eos>.
            candidates = _cached_top_k(ctx, fetch_k + len(seen))
            for word, count in candidates:
                if word in seen or (not allow_eos and word == EOS):
                    continue
                seen.add(word)
                score = weight * (count / ctx_count)
                results.append(Prediction(word=word, score=score, source_order=ord_val))
                if len(results) == k:
                    return results
        return results

    def generate_sentence(
        self,
        seed_words: list[str] | None = None,
        max_len: int = 25,
        top_k_sample: int = 15,
        temperature: float = 0.9,
        seed: int | None = None,
    ) -> list[str]:
        """Generate a sample sentence by sampling from the Markov chain."""
        rng = random.Random(seed)
        tokens: list[str] = [w.lower() for w in seed_words] if seed_words else []

        for _ in range(max_len):
            ctx = tuple(tokens) if tokens else (BOS, BOS)
            # Sample from top_k_sample candidates at the highest active backoff level (or fixed order).
            candidates: list[tuple[str, float]] = []
            for ord_val in (range(self.order, 0, -1) if self.backoff else [self.order]):
                eff_ctx = self._effective_context(ctx, order=ord_val)
                ctx_count = self.store.get_context_count(eff_ctx)
                if ctx_count > 0:
                    raw = self.store.top_k_next(eff_ctx, k=top_k_sample)
                    if raw:
                        candidates = [(w, cnt / ctx_count) for w, cnt in raw]
                        break

            if not candidates:
                break

            words, probs = zip(*candidates)
            if temperature <= 0:
                chosen = words[0]
            else:
                scaled = [math.pow(p, 1.0 / temperature) for p in probs]
                total = sum(scaled)
                weights = [s / total for s in scaled]
                chosen = rng.choices(words, weights=weights, k=1)[0]

            if chosen == EOS:
                if len(tokens) >= 3:
                    break
                # Avoid trivially empty 1-2 word sentences if non-EOS options exist.
                non_eos = [(w, p) for w, p in candidates if w != EOS]
                if not non_eos:
                    break
                words2, probs2 = zip(*non_eos)
                chosen = rng.choices(words2, weights=probs2, k=1)[0]

            tokens.append(chosen)

        return tokens

    def evaluate(self, test_sentences: list[list[str]], include_eos: bool = False) -> EvaluationResult:
        """Evaluate Top-1 accuracy, Top-3 accuracy, Perplexity, and sparsity hit rates on held-out sentences."""
        total = 0
        top1_hits = 0
        top3_hits = 0
        ctx_hits = 0
        ngram_hits = 0
        log_prob_sum = 0.0
        has_zero_prob = False
        pred_cache: dict[tuple[str, ...], list[str]] = {}
        top_k_cache: dict[tuple[str, ...], list[tuple[str, int]]] = {}

        for sent in test_sentences:
            if not sent:
                continue
            padded = [BOS, BOS, *sent, EOS]
            end_idx = len(padded) if include_eos else len(padded) - 1
            for i in range(2, end_idx):
                target = padded[i]
                history = (padded[i - 2], padded[i - 1])
                total += 1

                eff_ctx = self._effective_context(history, order=self.order)
                if self.store.get_context_count(eff_ctx) > 0:
                    ctx_hits += 1
                if self.store.get_ngram_count(eff_ctx, target) > 0:
                    ngram_hits += 1

                pred_words = pred_cache.get(eff_ctx)
                if pred_words is None:
                    pred_words = [
                        p.word
                        for p in self.predict_top_k(
                            history,
                            k=3,
                            allow_eos=include_eos,
                            _top_k_cache=top_k_cache,
                        )
                    ]
                    pred_cache[eff_ctx] = pred_words

                if pred_words and pred_words[0] == target:
                    top1_hits += 1
                if target in pred_words:
                    top3_hits += 1

                prob = self.probability(history, target)
                if prob <= 0.0:
                    has_zero_prob = True
                else:
                    log_prob_sum += math.log(prob)

        perplexity = math.inf if (has_zero_prob or total == 0) else math.exp(-log_prob_sum / total)
        return EvaluationResult(
            order=self.order,
            smoothing_k=self.smoothing_k,
            backoff=self.backoff,
            total_predictions=total,
            top1_accuracy=top1_hits / total if total else 0.0,
            top3_accuracy=top3_hits / total if total else 0.0,
            perplexity=perplexity,
            context_hit_rate=ctx_hits / total if total else 0.0,
            ngram_hit_rate=ngram_hits / total if total else 0.0,
        )


def build_transition_matrix(
    store: NGramStore,
    top_n: int = 12,
    smoothing_k: float = 0.0,
) -> tuple[list[str], np.ndarray]:
    """Build a row-stochastic bigram transition matrix over the top_n words plus an <other> bucket."""
    top_words = [w for w, _ in store.top_k_next((), k=top_n + 2) if w != EOS][:top_n]
    labels = [*top_words, "<other>"]
    n = len(labels)
    matrix = np.zeros((n, n), dtype=np.float64)

    top_set = set(top_words)
    vocab_total = store.vocab_size() + 1

    for i, w_prev in enumerate(top_words):
        followers = store.get_next_word_counts((w_prev,))
        ctx_count = sum(followers.values())
        other_count = sum(cnt for w, cnt in followers.items() if w not in top_set)

        denom = ctx_count + smoothing_k * vocab_total if smoothing_k > 0 else ctx_count
        if denom == 0:
            matrix[i, :] = 1.0 / n
            continue

        for j, w_next in enumerate(top_words):
            c = followers.get(w_next, 0)
            matrix[i, j] = (c + smoothing_k) / denom
        # Remaining probability mass goes into <other> so each row sums to 1.0.
        matrix[i, -1] = max(0.0, 1.0 - matrix[i, :-1].sum())

    # Aggregate row for <other> transitions from unigram distribution over top_words vs <other>.
    total_toks = store.get_total_tokens()
    if total_toks > 0:
        for j, w_next in enumerate(top_words):
            matrix[-1, j] = store.get_unigram_count(w_next) / total_toks
        matrix[-1, -1] = max(0.0, 1.0 - matrix[-1, :-1].sum())
    else:
        matrix[-1, :] = 1.0 / n

    return labels, matrix

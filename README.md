# Markov Chain Next-Word Predictor

A statistical next-word prediction and text generation system trained on Project Gutenberg books, comparing **DSA** (`NestedHashMapStore`, `NGramTrieStore`) and **DBMS** (`SQLiteNGramStore`) backends alongside **Markov chain theory vs. experiment** (model order, corpus size, sparsity, smoothing, perplexity, and trigram→bigram→unigram backoff).

## Project Structure

- `src/download_corpus.py`: Downloads 4 Project Gutenberg books (*Pride and Prejudice*, *Sherlock Holmes*, *Moby-Dick*, *Alice's Adventures in Wonderland*) into `data/`.
- `src/corpus.py`: Strips Gutenberg boilerplate, tokenizes sentences, and creates a deterministic 85%/15% block-stratified train/test split.
- `src/storage.py`: Implements three parity-tested storage backends:
  - `NestedHashMapStore` (nested Python `dict`s)
  - `NGramTrieStore` (unified word-level Prefix Trie for unigrams, bigrams, and trigrams)
  - `SQLiteNGramStore` (normalized `vocab`, `bigrams`, and `trigrams` tables with composite `(w1_id, count DESC)` / `(w1_id, w2_id, count DESC)` indexes)
- `src/markov_model.py`: Implements MLE conditional probabilities, row-stochastic transition matrices, Add-*k* / Laplace smoothing, Stupid Backoff & adaptive interpolated backoff (trigram → bigram → unigram), top-3 prediction, sentence generation, and held-out Top-1 / Top-3 accuracy & perplexity evaluation.
- `src/experiments.py`: Runs the full evaluation, sparsity analysis, learning curves, and DBMS-vs-DSA speed benchmarks; outputs `results/experiment_results.json` and 4 figures in `results/`.
- `src/cli.py`: Interactive and one-shot CLI for top-3 suggestions and sentence generation.
- `tests/test_predictor.py`: Pytest unit tests verifying storage parity, probability normalization, transition matrices, backoff, and evaluation.

## Usage

```powershell
# Run unit tests
pytest -v

# Run full experiments and regenerate charts in results/
python -m src.experiments

# Predict top-3 next words
python -m src.cli --backend trie --context "sherlock holmes"

# Generate sample sentences
python -m src.cli --backend hashmap --generate 5

# Interactive mode
python -m src.cli --backend trie
```

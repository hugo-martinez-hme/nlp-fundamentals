# NLP Fundamentals

![Tests](https://github.com/hugo-martinez-hme/nlp-fundamentals/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)

Byte-level tokenization, subword embeddings and text classification implemented from first principles in Python and NumPy, with an emphasis on algorithmic efficiency and empirical evaluation.

Originally developed as two university NLP projects. This repository brings the implementations and experimental reports together as a single pipeline. No PyTorch, TensorFlow, scikit-learn or external tokenizer is used.

## Highlights

- **27× faster BPE training** in the reported 1,000-token experiment.
- **149× faster BPE encoding** in the reported 10,000-token experiment.
- **4.97× faster Skip-gram training** with NumPy mini-batches (batch size 1,024).
- Up to **76.75% binary test accuracy** and **50.83% six-class test accuracy** (different batch configurations).

These are historical single-run results from the original reports, not timings measured on the current checkout or general performance guarantees.

## Architecture

```mermaid
flowchart TD
    A[Raw UTF-8 documents] --> B[Byte-level BPE]
    B --> C[Skip-gram with negative sampling]
    C --> D[Mean-pooled document embeddings]
    D --> E[Binary logistic regression]
    D --> F[Multiclass softmax regression]
```

The first project compares two BPE implementations. The second uses the baseline BPE tokenizer and compares loop-based and vectorized embedding training.

## 1. Byte-level BPE

The tokenizer starts with all 256 byte values, performs merges within each document without pretokenization, and reconstructs UTF-8 text by concatenating bytes before decoding.

The baseline scans the corpus for pair frequencies on every merge. The incremental implementation uses parallel linked-list arrays, an inverted index of pair occurrences, and a lazily updated heap with deterministic tie-breaking. Encoding uses a priority heap of applicable merges instead of repeatedly scanning the entire input for every learned merge.

### Training benchmark

Reported on a corpus of 1,500 lines:

| Vocabulary | Baseline (s) | Incremental (s) | Reported speedup |
| ---: | ---: | ---: | ---: |
| 300 | 6.14 | 1.44 | 4.25× |
| 500 | 29.38 | 2.45 | 12.01× |
| 1,000 | 87.67 | 3.24 | 27.05× |

### Encoding benchmark

Reported on a test text of 26,942 characters:

| Vocabulary | Baseline (ms) | Incremental (ms) | Reported speedup |
| ---: | ---: | ---: | ---: |
| 2,000 | 1,490.57 | 25.77 | 57.84× |
| 10,000 | 5,460.87 | 36.70 | 148.80× |

The baseline performs up to O(MN) work for M merges and N input tokens. The incremental implementation avoids full rescans; however, the current encoder still builds its merge-rank dictionary on each call, and the trainer computes minimum occurrence positions and sorts selected occurrences. Its runtime is therefore not strictly independent of vocabulary size, nor is every index update constant-time.

[Original BPE report (Spanish)](docs/bpe-report-es.md)

## 2. Skip-gram and text classification

Skip-gram learns 100-dimensional subword embeddings using negative sampling, frequency-based subsampling and a dynamic context window. The vectorized implementation builds and shuffles positive pairs, computes batch gradients using NumPy and accumulates repeated-index updates with `np.add.at`.

Document vectors are mean-pooled, L2-normalized and standardized using training-set statistics. Binary logistic regression and multiclass softmax regression implement their own gradients, prediction and metrics.

| Configuration | Training (s) | Binary accuracy | Six-class accuracy | Macro F1 (six classes) |
| --- | ---: | ---: | ---: | ---: |
| Loop baseline | 188.46 | 75.75% | 49.42% | 49.17% |
| Batch 64 | 44.07 | 75.00% | 50.08% | 50.05% |
| Batch 256 | 41.75 | 74.75% | 49.75% | 49.66% |
| Batch 1,024 | **37.91** | 75.75% | **50.83%** | **50.56%** |
| Batch 4,096 | 42.71 | **76.75%** | 49.67% | 49.43% |

![Original training time and classification accuracy comparison](results/comparativa_vectorizado.png)

The six-class baseline has a balanced-test-set chance accuracy of 16.67%. Its confusion matrix illustrates the difficulty of separating related topics with simple mean-pooled subword features.

![Original six-class baseline confusion matrix](results/confusion_matrix_softmax.png)

[Original training logs and analysis (Spanish)](results/original-results-es.txt)

## Getting started

Run commands from the repository root. Python 3.11 is used in the proposed CI configuration; Python and dependency versions from the historical experiments are unknown. The dependencies below match the environment used for the added smoke tests.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m unittest discover -s tests -v
```

### Try BPE without external data

```bash
printf 'hello world\nhello NLP\nhola mundo\nhola PLN\n' > data/demo.txt
python -m nlp_fundamentals.tokenization.bpe_incremental compare data/demo.txt 300
python -m nlp_fundamentals.tokenization.bpe_incremental train data/demo.txt data/demo.plk 300
python -m nlp_fundamentals.tokenization.bpe_incremental eval data/demo.plk 'hello, ¡hola! 🌍'
```

### Run the embedding and classifier experiments

See [data/README.md](data/README.md) for the required local inputs and security notes. For the original P2 results, use your trusted original `modelov1.plk` and the original datasets. To train a fresh baseline tokenizer instead, use `python -m nlp_fundamentals.tokenization.bpe train data/corpus_full.txt modelov1.plk 500` (potentially slow and not guaranteed to recreate the original model).

```bash
python -m nlp_fundamentals.embeddings.skipgram
python -m nlp_fundamentals.classification.logistic
python -m nlp_fundamentals.classification.softmax
python -m nlp_fundamentals.embeddings.skipgram_vectorized
```

Run the modules with `python -m` as shown; the editable install makes the package importable. Only load trusted pickle files. The compatibility loader supports historical tokenizer class names.

The first script writes `data/embeddings.txt`; the next two evaluate those embeddings. The last independently trains and compares the loop and four vectorized configurations. Generated plots are written to the root and ignored by Git; the original figures in `results/` remain unchanged.

## Repository layout

```text
src/nlp_fundamentals/
  tokenization/
    bpe.py                    Baseline BPE
    bpe_incremental.py        Incremental BPE
    serialization.py          Legacy tokenizer loading
  embeddings/
    skipgram.py               Loop-based Skip-gram
    skipgram_vectorized.py    Batched Skip-gram and comparison
  classification/
    logistic.py               Binary logistic regression
    softmax.py                Multiclass softmax and metrics
tests/                        Synthetic-data smoke tests
data/README.md                Local dataset setup
docs/                         Original BPE report
results/                      Historical logs and figures
```

## Limitations and future work

- The original P1 corpus and hardware/software benchmark configuration are not documented in the supplied archive. Re-run benchmarks across multiple seeds and report variance and environment details.
- The Skip-gram variants differ in pair order, mini-batch updates and negative sampling (the vectorized implementation may repeat negatives within a row). The measured speedup is an end-to-end implementation comparison, not an isolated vectorization ablation. The batch code sums contributions rather than explicitly dividing by batch size.
- Validate dataset provenance, redistribution terms and possible overlap between the embedding training corpus and test documents before interpreting the test results as fully held-out evaluations.
- Cache merge ranks, harden cache invalidation and replace pickle-based serialization with a portable format.
- The current tests cover selected small examples, not exhaustive equivalence or full training reproducibility.

## Attribution and licensing

Developed as university coursework by Hugo Martínez Estévez. Some original comments contain assignment instructions. Verify the course's publication policy, third-party material permissions and dataset licensing before making this repository public. No open-source license is asserted in this prepared version.

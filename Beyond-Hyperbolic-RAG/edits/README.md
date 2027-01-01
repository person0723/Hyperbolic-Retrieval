# Study IV · Can two semantic edits commute?

[Paper](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Capacity calculation](capacity.py) · [Integrable fields](shear.py) · [Measurements](results/)

Changing two separate slots in a sentence gives the same final text in either order. We ask whether the frozen representation can implement every level permutation with shared affine maps, how well learned edits predict a withheld sentence, and whether an edit-compatible metric improves retrieval. These questions have different answers.

## Main result

For a single wording, independent permutations of two vocabularies split the centered grid into components of sizes **n − 1**, **m − 1** and **(n − 1)(m − 1)**. An exact affine group action must retain an entire component if it uses any part of it. In 384 dimensions a 24 × 24 grid cannot carry the 529-dimensional interaction component. This obstruction concerns **all** vocabulary permutations, including their action on unaffected cells. Source-specific translations and more general nonlinear edits are outside that constraint.

The paper derives an integer optimization for the infimum of the distance to an exactly realizable grid, including multiple wordings. On nested medical vocabularies, the single-wording cost jumps from numerical zero at 19 terms per slot to 4.21% of centered squared energy at 20, averaged over four wordings. Fitting a different approximate map per permutation to the unchanged 20 × 20 grid costs only 0.24%. The jump in the exact constraint does not imply a jump in ranking error.

![Dimension threshold and interaction by encoder depth](figures/capacity.png)

## Predicting actual edits

We encoded 9,984 controlled prompts locally with the same frozen all-MiniLM-L6-v2 weights as the earlier studies. Four folds hold out complete pairs. Six wordings fit each chart, two additional wordings on observed pairs select a strength, and four unseen wordings evaluate each intervention. All methods are given the slot labels. The flat shear adapts the edit to a wording signal that the transformation itself preserves. Its vector fields commute and have explicit inverses.

| Two-step method | Medical squared error | Sport squared error |
|---|---:|---:|
| Translation | 0.12586 | 0.07442 |
| Joint reversible swap | 0.11133 | 0.07568 |
| Joint overwrite | 0.11377 | 0.08068 |
| Flat shear | 0.10745 | 0.07923 |
| Free shear | 0.10715 | 0.07912 |

Enforcing a zero Lie bracket did not improve endpoint error over the unconstrained control. Simple translation is very competitive. Near-perfect retrieval of a target wording with explicit nouns should not be generalized to open-ended retrieval.

## Retrieval with real titles

On 378 co-indexed MeSH pairs, the additive prototype scores 0.15043 nDCG@10 against 0.13937 for one literal prompt. A stronger comparator, concatenating the two preferred terms, scores 0.16425. The crossed uncertainty ranges include zero for both of these prototype comparisons. This task uses metadata as relevance. Official BEIR results are separate.

| Official test nDCG@10 | NFCorpus | SciFact |
|---|---:|---:|
| Original cosine | 0.28842 | 0.56442 |
| Orthogonalized contrast spaces | 0.28767 | 0.55222 |
| Fully permutation-compatible metric | 0.27962 | 0.54842 |
| Development-selected group strength | 0.28668 | 0.55362 |

![Endpoint errors and sensitivity to query wording](figures/retrieval.png)

We reuse title-only collections and previously examined test sets. No generation experiment was run. The 384-dimensional metric comparison holds the index payload fixed. Sequential scan timings are supplied for inspection and vary with CPU load.

## Reproduce

Run all commands from **Beyond-Hyperbolic-RAG**, one directory above this README. Python 3.12 was used. For offline checks, the parent dependencies suffice.

```bash
python -m unittest edits.test_edits
python -m edits.verify
python -m edits.plot
```

For a full build use a clean checkout. This downloads the parent inputs and the 2025 MeSH file, verifies checksums, fills missing real-title caches, generates prompts and overwrites this study's tables and figures.

```bash
python -m pip install -r edits/requirements.txt
bash edits/run.sh --fresh
(cd edits/paper && pdflatex -halt-on-error main.tex && pdflatex -halt-on-error main.tex)
```

If Study II caches and inputs are present, use `bash edits/run.sh` without the flag. The reported run reused the previous real-title and development caches and computed the entire new grid with [a NumPy forward pass](encode.py). The ONNX package reads the local weights. These study scripts do not invoke ONNX Runtime. The NumPy implementation agreed with 64 existing cached samples to below 10⁻⁶ maximum absolute error in pooled coordinates. The clean download and all-title NumPy regeneration path was not run end to end. Floating-point differences can affect ties. Use a clean data directory if changing inputs.

## Table guide

- [Design](results/design.json) contains every slot value, template and medical descriptor ID. [Parity](results/parity.json) compares the local forward pass with the parent caches.
- [Capacity](results/capacity.csv) and [threshold sweep](results/sweep.csv) report nearest exact grid loss (near), component counts, estimated rank, invariant span dimension, truncated map-fit residual (oracle) and the relaxed bound (floor). [Layers](results/layers.csv) measures interaction before and after unit normalization.
- [Operators](results/summary.csv), [per-cell results](results/targets.csv.gz), [single changes](results/single.csv), [metric costs](results/conditions.csv), [shear tuning](results/gains.csv) and [shear cells](results/shear.csv.gz) cover controlled edits. Each target cell averages three sources and four wordings. Error uses the first-slot-then-second order. Gap measures distance to the opposite order.
- [Conjunctions](results/conjunction.csv) and [per-pair scores](results/conjunction_pairs.csv.gz) use the first source and wording 8. [Wording sensitivity](results/wording.csv) and [underlying scores](results/wording_pairs.csv.gz) add bare terms and the other wordings. Crossed resampling draws the row and column vocabularies independently, then reweights observed cells.
- [Development](results/development.csv), [official BEIR](results/beir.csv) and [per-query records](results/queries.csv.gz) use public judgments. The group and span families use all cells of wordings 0–5. Dev-selected variants fix their NFCorpus choice before transfer to SciFact. Timing is reported in microseconds for precomputed queries. Hub and peak measure skewness and maximum top-ten occurrence count.

The repository owner proposed the geometric research direction. AI assisted with derivations, code, experiments and writing. See the [paper](paper/main.pdf) and [parent references](../REFERENCES.md). Data sources include PubMed and MeSH 2025 from the U.S. National Library of Medicine. Indexing may change. NLM does not endorse this study.

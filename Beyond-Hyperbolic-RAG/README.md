# Beyond-Hyperbolic-RAG

**Do separate radial coordinates improve dense retrieval?** This project tests a two-factor hyperbolic retriever against Euclidean, cosine and single-hyperbolic controls. It combines a mathematical analysis of token pooling with synthetic interventions, WordNet measurements and two real retrieval experiments.

[Read the paper](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Measured results](results/summary.csv) · [References and data](REFERENCES.md)

The research question and initial geometric directions came from the repository owner. AI assisted with the literature review, derivations, implementation, experiments and writing. This is an independent research report. It has no claimed publication status or institutional affiliation.

## Study V · Does interaction energy predict retrieval?

[Paper](orders/paper/main.pdf) · [Methods and reproduction](orders/README.md) · [Measurements](orders/results/)

In an ownership task, 96.82% of variation can be retained while all display-averaged assignments tie. A change of coordinates moves the assignment signal down one order. On NevIR a supervised rank-one score improves strict paired accuracy from 7.09% to 26.68% but fails at global search. Local swaps show no clear general retrieval gain.

## Study IV · Can two semantic edits commute?

[Paper](edits/paper/main.pdf) · [Methods and reproduction](edits/README.md) · [Measurements](edits/results/)

Independent vocabulary permutations place an exact dimension requirement on interactions. A 24 × 24 grid needs 529 dimensions for the interaction alone. We derive the approximation cost, construct reversible edits with vanishing Lie brackets and test 9,984 controlled prompts. The new edits reduce medical endpoint error but lose to simple translation on sport. Enforcing exact metric symmetry does not improve official retrieval over cosine.

## Study III · When can semantic transport be trusted?

[Paper](transport/paper/main.pdf) · [Methods, figures and reproduction](transport/README.md) · [Numerical results](transport/results/)

Does transport around a loop of medical contexts rotate semantic coordinates? On 1,404 titles we found an algebraic source of false replication. With direct descriptor adjustment, split agreement fell from 0.470 and 0.611 to −0.015 and 0.052 when we fitted each half separately. The study derives a noise correction and compares direct and flat paths on 623 retrieval queries. Development-selected transport did not improve either test collection over cosine.

## Study II · Can semantic roles identify a product geometry?

[Read the follow-up paper](paper/axes.pdf) · [LaTeX](paper/axes.tex) · [Results and reproduction guide](results/facets/README.md) · [Model](src/facets.py)

A title about diabetes and cholesterol can have a neighbour about the same disease or about the same substance. We link NFCorpus to PubMed indexing and use two MeSH branches to ask whether these relations can be separated, whether they have distinct hierarchies and whether the distinction helps retrieval.

**The roles are reproducibly distinguishable and partly shared.** Across 20 splits into disjoint title groups, unconstrained rank-32 subspaces overlap by 0.653 within a branch versus 0.464 across branches. The excess drops from 0.189 to 0.003 after permuting document metadata. We measure overlap by mean squared cosine of principal angles. Forcing the fitted projectors to be orthogonal would hide this distinction.

| Evidence | Observation | Interpretation |
|---|---|---|
| Partitioning 273 descriptors with the two branch labels hidden | Oriented ROC area 0.549 from co-indexing and 0.968 from PC1 of frozen preferred names | Expert terminology and encoder priors matter. The restricted vocabulary is known. |
| Which attribute does a neighbour share? | On 694 held-out anchors with a previously unseen pair, tree concordance is 0.789 and flat identifiers score 0.799 | The exact relation is readable with little need for tree paths. |
| Shared ancestry without exact matches | Tree 0.570, flat 0.560, shuffled paths 0.560 on 1,323 anchors | Evidence for extra hierarchy information is modest. |
| Crossed disease and chemical labels | Estimated interaction fraction falls from 0.251 to 0.084 after a within-cell variance adjustment on 8,047 overlapping rectangles | Within-cell variation can mimic interaction. The correction relies on sampling assumptions. |

![Semantic comparisons and paired retrieval effects](figures/roles.png)

**Retrieval still favors a shared angular representation in this experiment.** At 64 stored coordinates a variable-radius product beats single hyperbolic distance on the same projected titles, yet trails cosine on both collections. We then allowed 0, 16, 32, 48 or 64 shared coordinates. Every tested scoring family chose all 64 shared on NFCorpus development queries. Neither collection shows a clear advantage of the selected cosine representation over ordinary PCA cosine.

| nDCG@10 at 64 stored coordinates | NFCorpus | SciFact |
|---|---:|---:|
| Tree contrast, single hyperbolic | 0.2133 | 0.4427 |
| Tree contrast, product hyperbolic | 0.2189 | 0.4588 |
| Tree contrast, cosine | 0.2359 | 0.4732 |
| Selected shared scatter, cosine | 0.2400 | 0.4794 |
| PCA, cosine | 0.2446 | 0.4701 |

The follow-up uses supervised metadata for the branch models and no relevance labels for learning subspaces. The shared-dimension search and a separate query-weight experiment use development judgments. This is exploratory work on previously examined title-only benchmarks. We found no basis here for assigning an independent hyperbolic radius to each semantic role.

Source for the identifier snapshot and hierarchy — U.S. National Library of Medicine, PubMed and MeSH 2025. Indexing may change. NLM does not endorse this project.

## Study I · Main result

**On these frozen embeddings, keeping separate, variable radii hurt retrieval.** Fixing both radii recovered the loss. An average of two cosine similarities on the identical pooled directions reproduced almost all of that recovery. The evidence favors testing angular controls before paying for a more complex metric.

All 623 official BEIR test queries were scored against every candidate in their collection. Documents are represented by **titles only**. We use frozen all-MiniLM-L6-v2 token states with no gradient updates. This is a retrieval study. It does not evaluate generation, hallucinations, the trained HyTE encoders or leaderboard retrieval on full documents.

### nDCG@10 at 384 stored coordinates

| Method | SciFact | NFCorpus |
|---|---:|---:|
| Euclidean mean | 0.47844 | 0.27886 |
| Cosine mean | 0.56442 | 0.28842 |
| Single hyperbolic distance on the exponential of the mean | 0.45560 | 0.25972 |
| HypRAG-style OEM, p = 1 | 0.49328 | 0.27959 |
| Anchored product with variable radii (Routed) | 0.45134 | 0.24887 |
| Same tangent vectors with one hyperbolic metric (SingleMatch) | 0.39340 | 0.20667 |
| Same tangent vectors with Euclidean distance (FlatMatch) | 0.50486 | 0.28224 |
| Same tangent vectors with cosine (AngleMatch) | 0.56471 | 0.29661 |
| Product with unit radii (Shell) | 0.56525 | 0.29602 |
| Mean of the two corresponding cosines (BlockCos) | 0.56522 | 0.29597 |

Values average three common rotations. Single-space rotations at full width are mathematically redundant. Splitting the space introduces a dependence on the rotation. All main methods store the same number of FP32 coordinates. L2, single H and the product have total intrinsic dimension D. Normalizing to a sphere or a pair of shells constrains the effective dimension to D−1 or D−2. A separate four-coefficient length adjustment appears only in the exploratory follow-up.

The product improves on the matched single hyperbolic metric by 0.05794 and 0.04220. It loses to the matched Euclidean metric on both collections. Shell minus plain cosine is +0.00083 on SciFact (paired 95% interval −0.00760 to +0.00888) and +0.00760 on NFCorpus (+0.00204 to +0.01338). **Shell minus BlockCos is only +0.000032 and +0.000058.** A comparison with plain cosine alone conflates token weighting, pooling and geometry. Intervals are exploratory, conditional on the three rotations, and unadjusted for multiple comparisons.

![Retrieval metrics by dimension and paired differences](figures/retrieval.png)

### What happened to the radii?

- The two title radii correlate at approximately 0.90 and 0.91 (Spearman, seed 17). Both correlate negatively with length. Removing a log-length trend alone helped SciFact and hurt NFCorpus. Shrinking variation toward a common radius helped both. The [follow-up](results/length.csv) was designed after seeing initial results.
- For 384 dimensions the SciFact and NFCorpus indexes occupy 7,961,088 and 5,580,288 bytes. Median scan plus sort times for BlockCos were 1.34 and 0.84 ms, compared with 3.79 and 2.41 ms for Shell in an [interleaved CPU replay](results/interleaved.csv). Absolute times are machine dependent and exclude tokenization and encoding.
- On two synthetic trees, factor alignment improved global distance fidelity, while Euclidean distance often recovered more immediate neighbors. On 1,024 WordNet synsets the correlation between root depth and unnormalized gloss mean norm was only 0.122. The study does not establish independent semantic hierarchies in language.

## Mathematical results

[HypRAG](https://arxiv.org/abs/2602.07739v2) Theorem 4.7 compares the projected time coordinate of the Outward Einstein Midpoint to its p = 0 counterpart. Under its displayed convention, use three copies of (5/4, 3/4) and one of (5/3, −4/3) in a hyperbolic line. The signed Klein coordinate changes from 17/215 to −13/725. Its magnitude decreases, so the projected time decreases. On real frozen states at full width, the corresponding intrinsic radius decreased by more than 10⁻⁶ on 26 of 5,183 SciFact titles and 48 of 3,633 NFCorpus titles. Most titles moved outward. These counts concern the frozen map used here.

The paper gives the exact covariance sign criterion, proves uniqueness for a concentration-dependent radial regularizer, derives a scale-sensitive obstruction for product squares and bounds the discrepancy between fixed-radius scoring and two-view cosine. See [the tests](tests/test_geometry.py) for numerical checks.

![A geodesic counterexample and angular cancellation](figures/geometry.png)

## Reproduce

Use Python 3.12 on Linux with Bash, curl, unzip and sha256sum. The full run needs network access to Hugging Face, the BEIR data host and the NLTK WordNet distribution. It writes local caches under `data/` and regenerates the tracked results and figures. Allow several GB of disk for the environment and cache. CPU inference is sufficient.

```bash
git clone https://github.com/person0723/Beyond-Hyperbolic-RAG.git
cd Beyond-Hyperbolic-RAG
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash experiments/run.sh
```

For a fast check without downloading weights or corpora, run these commands after installing dependencies. The analysis checks all four metrics against per-query scores and regenerates the bootstrap intervals.

```bash
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m experiments.analyze
python -m experiments.plot
```

With caches present, `python -m experiments.replay` reconstructs the full-width seed-17 comparison and checks all 16 main models. The full run also reports interleaved timing. Hardware and floating-point tie breaking can affect timings and a few near-tied ranks. To rebuild the paper with a standard TeX Live installation, run the following from the repository root.

```bash
cd paper
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

## Repository guide

| Path | Contents |
|---|---|
| [src/geometry.py](src/geometry.py) | Lorentz chart, centroid, product and matched scorers |
| [src/corpus.py](src/corpus.py) | BEIR loading, frozen FP32 ONNX inference and token caches |
| [experiments/run.sh](experiments/run.sh) | Study I experiments and input checksums |
| [results/geometry.csv](results/geometry.csv) | Quartet gaps, spectral bounds, kNN Ollivier curvature and local dimension |
| [results/synthetic.csv](results/synthetic.csv) | Synthetic tree stress, distance correlation and neighbor recall |
| [results/](results/) | Per-seed CSVs, compressed per-query scores, radius diagnostics, sensitivity tests and timings |
| [results/paired.csv](results/paired.csv) | Paired query bootstrap after seed averaging |
| [results/angular_paired.csv](results/angular_paired.csv) | Shell versus BlockCos using the same two directions |

The full grid uses dimensions 64, 128 and 384, seeds 17, 29 and 43, plus two scale probes at full width. Metrics include Recall@10/100, graded nDCG@10, full MRR, top-10 occurrence skewness and maximum occurrence. The primary CSV timing fields are sequential scan measurements in microseconds for seed 17 only. Prefer the separate interleaved replay for full-width latency comparisons. The data and model retain their upstream terms.

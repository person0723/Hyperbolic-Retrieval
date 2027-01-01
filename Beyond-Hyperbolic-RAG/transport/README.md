# Study III · When can semantic transport be trusted?

[Paper](paper/main.pdf) · [LaTeX](paper/main.tex) · [Geometry](geometry.py) · [Noise correction](energy.py) · [Results](results/)

We ask whether two semantic coordinates return to their starting orientation after moving through several medical contexts. The graph consists of eight MeSH roots at a time. The planes measure how frozen title vectors covary with two scores derived from the opposite branch's descriptor names. Our connection compares these planes by the orthogonal polar factor. This provides a testable model of path dependence. Its curvature depends on the construction.

## The central finding

**A split-half check can reproduce the same spurious loop perfectly.** If full-sample weights remove an additive signal, their restrictions to complementary halves produce opposite responses. The leading loop coefficient is quadratic, so both signs give the same loop. Separate fits avoid that identity.

| Context | Shared weights | Separate fits | Direct-adjustment rotation p |
|---|---:|---:|---:|
| Disease, varying chemicals | 0.470 | −0.015 | 0.219 |
| Chemical, varying diseases | 0.611 | 0.052 | 0.104 |

These are mean cosines of 56 signed triangle coefficients over 50 splits of 1,404 eligible NFCorpus titles, after adjustment for individual descriptors. The rotation test concerns the additive response model. Failure to reject alone cannot establish flatness.

![Split-sample comparison and conditional rotation reference](figures/replication.png)

## Why the target matters

The paper proves a small-tilt expansion, an obstruction to split replication, an exact rotation second moment, a Gaussian correction for squared leading holonomy and a criterion for a positive semidefinite transport kernel. A synthetic field with varying planes and zero leading holonomy still rejected the additive reference in 73 of 150 runs at the largest amplitude. In separate simulations, the energy correction recovered both zero and nonzero signals within Monte Carlo uncertainty. The real embeddings need not satisfy its Gaussian assumptions.

![Naive and adjusted energies against known signals](figures/calibration.png)

## Does direct transport help retrieval?

Compare a direct path with a flat path through a common reference plane, keeping the local coordinates fixed. We use the same title-only benchmarks as [Study II](../paper/axes.pdf). For three of four designs, NFCorpus development nDCG@10 chose the zero-tilt cosine baseline. In the remaining design, direct transport scored 0.28816 on NFCorpus and 0.56402 on SciFact, compared with cosine at 0.28842 and 0.56442. Bootstrap intervals included zero improvement. This is exploratory retrieval research with a frozen encoder. It includes no generation experiment.

## Reproduction

Use the [parent environment](../requirements.txt). Run all commands from **Beyond-Hyperbolic-RAG** inside the unified repository.

```bash
python -m unittest transport.test_transport
python -m transport.verify
```

The two commands above need no encoder or data downloads. Checks cover gauge changes, a spherical triangle of known area, all balanced splits of an eight-row example, an additive counterexample, the Haar second moment, the energy formula and the transport score. Verification reads 672 triangle rows and 14,952 query records, reconstructs development choices and checks paired bootstrap intervals. The latter records include the cosine, flat and polar scores for the selected settings and a fixed stress test.

For a fresh numerical run, first build the [Study II inputs and caches](../results/facets/README.md). The following commands also work from existing Study II caches if the first line is skipped.

```bash
bash experiments/facets.sh
bash transport/run.sh
(cd transport/paper && pdflatex -halt-on-error main.tex && pdflatex -halt-on-error main.tex)
```

The runner overwrites this study's tables and figures. It reads the parent metadata snapshot and MeSH release, the title and development token caches, and the descriptor-name cache. It performs no model inference. The reported run used those existing caches. No new end-to-end encoder run was performed. For a synthetic-only experiment run `python -m transport.power` and `python -c "from transport.energy import simulate; simulate()"`.

## Results guide

| Tables | Reading the rows |
|---|---|
| [Triangles](results/triangles.csv), [scales](results/scales.csv), [summary](results/summary.csv) | C or D names the context branch. PC 1 denotes the first pair, PC 3 the next pair. Triangle angles are radians at tilt 3. Scale summaries use degrees. The distinct-index quantity omits repeated mean terms. |
| [Shared fits](results/split.csv), [replication](results/replicate.csv), [additive stress](results/stress.csv) | Shared thinning versus half-specific nuisance fits. A blank cosine denotes vanishing responses. The 50 splits reuse titles. |
| [Rotation references](results/null.csv), [moments](results/moments.csv) | Analytic expectations and Monte Carlo upper-tail proportions. The ratio column uses the simulated mean. The figure uses the analytic mean. |
| [Energy](results/energy.csv), [calibration](results/calibration.csv), [power](results/power.csv) | Gaussian working model and separate synthetic experiments. Negative estimates are preserved. |
| [Development](results/dev.csv), [retrieval](results/retrieval.csv), [per-query](results/queries.csv.gz) | Paired differences subtract cosine or the flat comparator from polar nDCG. Recall, MRR, skewness and peak in the summary refer to polar transport. The fixed tilt of 12 is a sensitivity check. |

The repository owner proposed this question. AI assisted with proofs, code, experiments and writing. See the [paper bibliography](paper/main.pdf) and [parent sources](../REFERENCES.md). Source data include U.S. National Library of Medicine PubMed and MeSH 2025. Indexing can change. NLM does not endorse this project.

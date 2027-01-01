# Lorentz-Low-Rank

**How much does the unit diagonal cost when compressing a hyperbolic Gram matrix?** This project studies that cost, how to fit the compressed factors without storing all pairs, and how to insert new queries into a frozen index.

[Research note (PDF)](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Literature and scope](REFERENCES.md) · [Raw measurements](results/metrics.csv)

The project began with the repository owner's research idea of direct Lorentz Gram approximation. AI assisted with literature review, derivations, code, experiments and writing. This is a computational research note. The results have not been independently peer reviewed. No claim of publication, affiliation or priority is made.

**Follow-up study** · [Exact top-h calibration along hyperbolic geodesics](paper/query.pdf) · [Findings and reproduction](#frozen-index-query-calibration)

## Mathematical results

Let the input be a matrix of future unit hyperboloid points. In the positive-time convention the compression objective is

$$
\min_Y \left\|W(XJ_dX^\top-YJ_kY^\top)W\right\|_F^2,
\qquad y_i^\top J_k y_i=1,\quad y_{i0}>0.
$$

- **Trace correction.** Write the negative eigenvalues of the weighted source Gram as minus the decreasing positive magnitudes $b_j$. Let $L=\sum_{j>k} b_j$ and $T=\sum_{j>k}b_j^2$. A free fit costs at least $T+L^2/(k+1)$. Prescribed radii give $T+L^2/k$ using the spectrum of the weighted spatial PSD Gram instead. The paper gives a family with equality and a closed soft-penalty path in a spectral frame.
- **Computable near-optimality.** A signed diagonal Lagrange dual improves the trace bound. On 42 small trials the largest ratio of the fitted weighted squared strain to this lower bound was 1.00991 (rounded). This is a floating-point check of a mathematical bound. It certifies neither relative stress nor recall.
- **RAP and ranking.** Two-dimensional subspace conditioning controls relative chord length after normalization. This removes the radius and separation assumptions from one finite-set proof for Gaussian RAP. The constant is too conservative for the experimental dimensions. A separate theorem gives the infimal squared relative row error needed to lose a specified number of neighbours.
- **New points.** With a full-rank frozen design, weighted cross-Gram insertion is a quadratic problem on a hyperboloid or sphere. Its global solution reduces to a scalar equation with a singular endpoint case. After preprocessing, cost is $O(dk+k^2+Bk)$ for $B$ bisections. Searching documents is separate.

## What worked

For the specified varied-radius benchmark, $128$ points in dimension $32$ were reduced to dimension $8$. These are means over PCG64 seeds 0, 1 and 2. Each held-out query is compared with the same training documents.

| Method | Train MRE | Train R@5 | Train R@10 | Query MRE | Query R@5 |
|---|---:|---:|---:|---:|---:|
| Gaussian RAP | 7.92% | 32.76% | 48.96% | 7.78% | 32.92% |
| Tangent | 18.40% | 29.01% | 43.31% | 17.38% | 28.75% |
| Hydra | 6.56% | 42.14% | 54.84% | 6.74% | 39.17% |
| PCA-RAP | 5.63% | 50.10% | 61.61% | 6.10% | 43.54% |
| Matrix-free strain | 5.74% | 47.14% | 60.83% | 6.29% | 37.29% |
| Fixed stress | 5.56% | 53.91% | 63.83% | 6.20% | 39.17% |
| Free stress | 5.55% | 55.10% | 64.84% | 6.38% | 40.83% |
| Free stress + thresholds | 6.19% | 75.00% | 74.71% | 6.59% | 41.25% |

The ranking loss helps a fixed collection considerably. For queries, a second experiment keeps PCA-RAP documents and replaces only their query rule with constrained insertion using $w_i=1/t_i^2$. The exponent was chosen after exploration on seeds 3–12. On fresh seeds 13–42, query R@5 changed from **43.83% to 48.08%** for varied radii and **52.33% to 67.50%** for clusters. For fixed radii it changed from **27.67% to 27.00%**. The latter difference is small relative to seed variability. These are synthetic comparisons. Real-network checks use locally fitted karate club and Les Misérables embeddings. We did not evaluate pretrained language embeddings or downstream RAG.

![Training versus queries and paired changes for frozen PCA-RAP documents](figures/retrieval.png)

## Frozen-index query calibration

[Supplement (PDF)](paper/query.pdf) · [LaTeX](paper/query.tex) · [Algorithm](src/chords.py) · [Paired results](results/query/comparison.csv) · [Radius shift](results/query/shift.csv)

**A sharp bound for top lists.** Move a query along a prescribed geodesic. In Klein coordinates, each document score is affine along the chord. Any one document can belong to the top $h$ on at most $h$ intervals, including singleton ties. The bound is attained in the hyperbolic plane. For $m$ calibration queries this leaves at most $2mh^2$ changes to sweep for the exact best shared coefficient in real arithmetic. Scanning the index still costs work linear in the document count for fixed $m,h$ after scoring. Applying the fitted map to a new query takes $O(dk)$ before retrieval.

**Which endpoint to use?** We kept PCA-RAP documents fixed and interpolated between the direct query and a capped, centered regression of high-dimensional score differences. The target is overlap with the original ten neighbours on held-out queries. The four frozen Poincaré files and nine synthetic cases each use 20 splits with seeds 1000–1019, separate from the main paper.

| Frozen vectors | Direct PCA-RAP | Regression alone | Calibrated | Document proxies |
|---|---:|---:|---:|---:|
| mammal | 72.18% | 73.96% | 75.56% | 75.63% |
| bio-diseasome | 87.53% | 74.39% | 87.55% | 87.55% |
| ca-CSphd | 82.96% | 49.26% | 84.38% | 84.38% |
| phylo-tree | 96.95% | 49.85% | 96.89% | 96.95% |
| Equal-weight mean | 84.90% | 61.87% | 86.10% | 86.13% |

Using fixed power weights in the same calibrated regression gave 86.12%. The evidence supports calibration on these data, with no clear advantage for the proposed exposure weights. Document proxies exclude self matches. Splits hold out rows during compression only. Recovery of geometric neighbours does not measure semantic relevance or generation quality.

![Query recovery and paired split intervals](figures/query.png)

**A failure under radial shift.** In a follow-up test we calibrated on the inner half and evaluated on disjoint outer queries. A common affine coefficient can move a near-boundary query arbitrarily far. Section 8 derives a reparameterization with a uniform hyperbolic displacement bound and a list-stability certificate. On fresh splits of the same four files (seeds 2000–2019), mean outer overlap was 68.44% with the shared affine coefficient, 86.70% with the displacement budget, 85.88% with direct projection and 87.32% with document proxies. The budget mitigates the failure. It offers no unconditional improvement over a well-matched calibration set.

### Reproduce the supplement

Use the environment below and run from the repository root. The first run downloads [four verified files](experiments/real.py) from the Gensim and HoroPCA GitHub repositories to `../data`. All files in the cache are checked against SHA-256 digests. For an offline smoke test, run `python -m experiments.chords --cases varied --count 1 --out /tmp/chord-check`. The full commands regenerate the supplemental outputs in place.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m experiments.chords
python -m experiments.arc
python -m experiments.grid
python -m experiments.shift
python -m experiments.report_query
(cd paper && pdflatex -halt-on-error query.tex && pdflatex -halt-on-error query.tex)
```

Each case CSV has separate calibration and held-out scores. The `seconds` column covers the event sweep including event generation, excluding map fitting and endpoint scoring. In `shift.csv`, band identifies test rows, source names the calibration group or baseline, and parameter stores the affine coefficient or the budget parameter for sources ending in `-budget`.

## Reproduction of the main study

Run from the repository root. The tested environment used Python 3.12.16 and the pinned packages. The main study needs no GPU or external data downloads after installation. POSIX shell example follows.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m experiments.run --cases varied fixed --jobs 1 --out /tmp/lorentz-check
python -m experiments.verify /tmp/lorentz-check
```

For a full replay, use a fresh path for the main grid. The supplemental commands regenerate their corresponding tracked CSVs and plots. To refresh the main results in place, omit the output flag.

```bash
python -m experiments.run --jobs 1 --out /tmp/lorentz-full
python -m experiments.verify /tmp/lorentz-full
python -m experiments.refine
python -m experiments.holdout
python -m experiments.dual
python -m experiments.figures
cd paper
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The verifier compares nine numerical metrics against the committed reference and checks spectral inequalities on the replay. Different BLAS libraries, eigenspace choices and nonconvex optimizer trajectories can change individual results. The paper uses conventional LaTeX packages and embeds the vector figures. Its tables are static.

## Minimal example

```python
from experiments.data import sample, CASES
from src.strain import strain_fit, insertion
from src.geometry import angular_map, project

x, queries, _ = sample(CASES["varied"], seed=0)
docs, status = strain_fit(x, k=8)
query_map = insertion(x, docs)
queries_low = query_map(queries)

# Alternative for a frozen PCA-RAP index, with hard query radii
pca_docs = project(x, angular_map(x, 8))
weighted_map = insertion(x, pca_docs, fixed=True, w=x[:, 0]**-2)
weighted_queries = weighted_map(queries)
```

Use float64 arrays of shape (n, d+1) with time first. Points are stored on the unit hyperboloid. Scale physical radii by the square root of the curvature magnitude before lifting. For a new document, the same insertion code can append to a fixed reference set. It does not jointly reoptimize appended points.

## Repository guide

| Path | Contents |
|---|---|
| [src/geometry.py](src/geometry.py) | QR spectrum, projections, exact row cost and error floors |
| [src/strain.py](src/strain.py) | Small-product objective, gradients and query insertion |
| [src/fit.py](src/fit.py) | Relative stress, radius penalties, shared maps and top-list thresholds |
| [src/dual.py](src/dual.py) | Dense diagnostic for small instances |
| [experiments/data.py](experiments/data.py) | All 14 configurations and paired random streams |
| [results/metrics.csv](results/metrics.csv) | 15 methods × 14 conditions × 3 seeds × 2 splits |
| [results/bounds.csv](results/bounds.csv) | 168 trace bounds and maximum-error floors |
| [results/dual.csv](results/dual.csv) | Diagonal lower bounds and repaired dual candidates |
| [results/ablation.csv](results/ablation.csv) | Exploratory insertion weights |
| [results/holdout.csv](results/holdout.csv) and [paired.csv](results/paired.csv) | Fresh-seed comparisons and paired 95% intervals |
| [results/scale.csv](results/scale.csv) | Fit-only scaling, including query setup and 32-query accuracy |
| [tests/](tests/) | Geometry, gradients, exact cases, insertion and protocol tests |

**Reading the measurements.** MRE and worst are mean and maximum absolute relative errors. MAE and radial errors use physical length units. Local10 uses true top-ten neighbours. Order counts strict concordance over untied source comparisons. Tau is Kendall tau-b. Timings are wall seconds for fitting and batch microseconds per query for transformation. Peak MiB uses Python allocation tracing and may omit native workspaces. Blank cells are inapplicable. Solver status 1 indicates the iteration budget was reached in these runs (267 of 294 main fits). Use the column scaled in the strain training rows with the column dual of the matching case and seed to reproduce the primal-to-lower-bound ratio. The upper column in the dual file describes a different repair.

![Spectral gaps and memory use](figures/certificates.png)

The fit-only experiment reached 32,768 rows with about 102 MiB of traced allocations. The dense diagnostic and exact ranking evaluation are intended for small instances. The sampled stress mode uses order statistics of the sampled pool, which can miss global nearest neighbours. Further limitations and open problems are in the paper.

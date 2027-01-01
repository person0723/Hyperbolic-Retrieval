# Population optima for Lorentz compression

[Paper (8 pages)](paper/isotropic.pdf) · [LaTeX](paper/isotropic.tex) · [Numerical bounds](results/isotropic/brackets.csv) · [Transfer](results/isotropic/summary.csv) · [Spectral split](results/isotropic/residual_summary.csv)

The repository owner proposed approaching hyperbolic compression as a Lorentz Gram problem. AI assisted with derivation, code, literature review, experiments and writing. This research note follows [the finite-sample study](../Lorentz-Low-Rank/) and is maintained directly in the unified repository. The results have not been independently reviewed. We make no priority claim.

## Relative geodesic stress

[Follow-up paper (8 pages)](paper/geodesic.pdf) · [Proof source](paper/geodesic.tex) · [Implementation](src/geodesic.py) · [All measurements](results/geodesic/)

For a uniform shell of radius $r$ in curvature $-1$, let $b=\operatorname{arsinh}(\sinh r/\sqrt{2})$. As $k/d$ stays away from zero and one, the infimum over **all measurable maps** of expected squared relative distance error between independent points is

$$
\frac{\tanh^2 b}{4b^2}\left(\frac1k-\frac1d\right)+o(d^{-1}).
$$

Normalized orthogonal projection preserving radii attains the leading term. This asymptotic equivalence can be inaccurate at training dimensions. For $32\to8$ at radius 2 the leading term gives 0.007286, compared with numerical risk 0.010822.

Within the normalized projection family, the leading optimal common log multiplier on spatial length is

$$
p=\frac{\sinh^2 r-1}{4(\sinh^2 r+2)}\left(\frac1k-\frac1d\right).
$$

The limiting sign change occurs at radius 0.88137. The finite-dimensional crossing for $32\to8$ is about 1.01931. A local profile depending on projected length improves the optimal common shift by order $d^{-3}$ in the proportional regime. At $k=2$, a perturbation using one discarded sign strictly improves every constant output shell for sufficiently small amplitudes. See Section 6 for the logarithmic gain.

![Sign change, size of profile improvement and circle instability](figures/geodesic.png)

The [paired Monte Carlo trials](results/geodesic/paired.csv) use 32 independent batches, each with 12000 pairs plus an antithetic evaluation. The [quadrature sweep](results/geodesic/curves.csv) compares three orders. The [circle check](results/geodesic/circle.csv) resolves near-coincident azimuths separately. A stationary numerical profile does not certify an unrestricted finite-dimensional optimum.

On four frozen embedding collections, replacing fixed radii by the explicit profile for an orthonormal random frame reduced mean squared relative error from 0.002617 to 0.002582. Mean absolute relative error increased from 2.916% to 2.924%. Top-ten overlap stayed near 81.31%. The [transfer study](results/geodesic/transfer_summary.csv) applies the single-shell rule at each input radius as a heuristic, with 20 new splits per collection. Results here measure fidelity to original distances and neighbours.

Run from this directory with the environment and sibling project described below. The first two experiments require no downloads. Only the transfer experiment needs the external embedding cache.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m experiments.geodesic
python -m experiments.circle
python -m experiments.geodesic_transfer
python -m experiments.plot_geodesic
(cd paper && pdflatex -halt-on-error geodesic.tex && pdflatex -halt-on-error geodesic.tex)
```

## Lorentz Gram loss

How well could *any* measurable compression map do, given unlimited data? Let the spatial part of a hyperboloid point be $sU$, with $s=\sinh r$ of finite second moment and $U$ uniform on the unit sphere independently of $s>0$. Minimize the expected squared error in the Lorentz inner product of two independent points.

- **Free radii.** In a suitable Lorentz frame an optimum exists with direction $P^\top U/\|P^\top U\|$ for any orthonormal $d$ by $k$ frame $P$. Its squared spatial length is a uniquely determined function of $s$ and $R=\|P^\top U\|$. The paper derives the strictly convex functional and a monotone scalar equation with two shared coefficients. This optimizes over arbitrary output laws, including deterministic maps.
- **Hard radii.** Normalized orthogonal projection attains the optimum. For $k\ge2$ normalized Gaussian projection has strictly greater expected strain. The uniform fixed-shell coupling connects directly to [Arya et al., Theorem 1](https://doi.org/10.1007/s10208-024-09678-3). Their problem fixes both uniform sphere marginals.
- **Partial symmetry.** Keeping a block of spatial coordinates $H$ exactly reduces the rest to another hyperboloid, after dividing time and residual coordinates by $\sqrt{1+\|H\|^2}$. The change of measure in Section 4 is essential. When residual directions are conditionally uniform the predicted fixed-radius loss is explicit. Using it to choose a block size on arbitrary data is a heuristic.

With $32\to8$ and radius two, the normalized population strain is 0.096603 with hard radii and about 0.088474 with free radii. A common multiplier of 0.956765 on spatial lengths already gives 0.088551. The optimal common multiplier for squared log half-chord loss is **1.030502**, in the opposite direction. Both adjustments increased mean absolute relative distance error on this shell. Neither changes same-shell rankings.

![Optimal scales and changes in top-ten overlap](figures/isotropic.png)

## What transferred

Equal-weight means over four pretrained collections and 20 splits per collection, seeds 5000–5019. MRE is mean absolute relative distance error. Overlap compares with the original top ten among held-out-query to training-document pairs. It is a geometric measure without semantic labels.

| Method | MRE | Top-ten overlap |
|---|---:|---:|
| Random orthonormal frame | 3.05% | 81.00% |
| Half exact, half random | 1.65% | 82.17% |
| Spatial spectrum | 2.24% | 81.48% |
| Spatial spectrum with fitted residual profile | 2.22% | 82.53% |
| Klein spectrum | **1.31%** | 82.76% |
| Klein spectrum with fitted residual profile | 1.61% | 83.99% |
| PCA-RAP on unit directions | 1.59% | **84.98%** |

The first campaign (3000–3019) compares Gaussian and orthonormal frames from the same random draw. Across the four frozen files their mean overlap was 79.02% and 81.09%. The second campaign used 4000–4019 to investigate the split and added time weighting after observing failures. The table uses fresh splits of the same files. These are conditional comparisons. Pretraining can involve every row. Selection on original spatial lengths can put excessive weight on distant documents.

## Reproduction

Clone the whole unified repository. From this directory, the local packages reuse [geometry](../Lorentz-Low-Rank/src/geometry.py), [data sources and SHA-256 checks](../Lorentz-Low-Rank/experiments/real.py) and [paired splits](../Lorentz-Low-Rank/experiments/chords.py) from the adjacent study. The default external cache is `../data`. No vector files are bundled. Tested with Python 3.12 and one BLAS thread.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m experiments.isotropic --parts transfer --cases varied --count 1 --out /tmp/pop-check
```

The following commands regenerate all tables and figures. The real-data steps require network access on first use. The LaTeX source uses standard AMS, booktabs, geometry, graphicx and hyperref packages.

```bash
python -m experiments.isotropic
python -m experiments.shell
python -m experiments.residual
python -m experiments.report_isotropic
python -m experiments.report_residual
(cd paper && pdflatex -halt-on-error isotropic.tex && pdflatex -halt-on-error isotropic.tex)
```

## Reading the data

- [Population solver](src/isotropic.py) and [residual map](src/residual.py) expect time-first float64 coordinates at unit curvature. An orthonormal basis can be reused across new queries. Transform time is linear in $dk$ plus a fixed number of scalar bisections. Full covariance fitting costs $O(nd^2+d^3)$.
- [Bounds](results/isotropic/brackets.csv) use 64, 1024 and 8192 equiprobable angular bins. The analytic bracket is exact in real arithmetic. Its numerical evaluation uses floating point. The scale column applies the same shell factor to mixtures without a claim of mixture optimality.
- [Independent pairs](results/isotropic/independent.csv) and [shell losses](results/isotropic/shell.csv) use 10000 disjoint pairs per row. Distances for different methods share pairs.
- [Transfer](results/isotropic/transfer.csv) records query microseconds per row and shared profile and PCA setup milliseconds, repeated for the matching split. Timings exclude retrieval. [Residual trials](results/isotropic/residual.csv) give selected dimension p and normalized unweighted strain. The predicted column is the unweighted residual model score divided by the same empirical denominator as strain, applicable only to the indicated fixed-radius sketches.
- Summary columns marked vs are paired mean differences. Half columns give half widths of 95% Student intervals conditional on the dataset, without correction for multiple comparisons. The main [finite study](../Lorentz-Low-Rank/REFERENCES.md) lists the embedding sources and related work. Additional references appear at the end of this paper.

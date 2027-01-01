# Semantic roles and product geometry

[Research note](../../paper/axes.pdf) · [Runner](../../experiments/facets.sh) · [Checks](../../experiments/axis_verify.py)

## Inspect the published measurements offline

Use the Python environment in the [root guide](../../README.md). From the repository root run

```bash
python -m unittest discover -s tests
python -m experiments.axis_verify
```

These commands need no data downloads or model initialization. They check the geometry, probe definitions, 340 retrieval summaries against 105,910 per-query records, 4,034 anchor rows against fold means, development choices, the shared-space experiment, overlap identities and corrected ratios. They do not regenerate embeddings.

## Regenerate from the frozen snapshot

```bash
bash experiments/facets.sh
(cd paper && pdflatex -halt-on-error axes.tex && pdflatex -halt-on-error axes.tex)
```

The first command downloads the base inputs and 2025 MeSH release, verifies SHA-256 hashes, builds missing title, name and development caches, then overwrites the measurements and figures. Use an empty data directory for a clean build. CPU and BLAS differences may affect near-ties and eigenvectors. After encoding, the numerical experiments use local files. The final checks during preparation used existing frozen embeddings. Fresh model inference was not repeated after adding the runtime telemetry opt-out.

**Source** — U.S. National Library of Medicine, PubMed and MeSH 2025. NLM does not endorse the study. Indexing may change. [NLM terms](https://www.nlm.nih.gov/databases/download/terms_and_conditions_mesh.html) · [Release](https://nlmpubs.nlm.nih.gov/projects/mesh/2025/asciimesh/d2025.bin) · [Hashes](../../experiments/facets.sha256)

[annotations.tsv](annotations.tsv) has no header. Each row contains an NFCorpus identifier, PMID and a space-separated list of descriptor identifiers. A dash indicates unavailable or empty indexing. We omit unmatched URLs. Tree branches are determined from the MeSH placement numbers. A descriptor identifier beginning with D does not by itself indicate the chemical branch. No article text is included. To inspect current indexing separately, run `python -m experiments.fetch_facets` after the base download. This fetches public PMID batches to `data/facets` and writes `headings.tsv` there, leaving the pinned file intact. Use a fresh batch cache for a live refresh.

## Reading the tables

| Files | Unit and meaning |
|---|---|
| [blind](blind.csv), [names](names.csv), [form](form.csv) | Descriptor partition tests. ROC area up to sign. In names, “characters” means string length. In form, “char” means character 2–4 gram TF–IDF. |
| [overlap](overlap.csv) | Disjoint-half overlap for unconstrained branch projectors. Same-branch excess is half the sum of cc and dd minus cross. |
| [probe](probe.csv), [folds](folds.csv), [anchors](anchors.csv) | Repetition, fold and individual anchor concordances respectively. Only tree and flat retain individual anchors. Prefix requires no direct overlap. Average anchors equally, then average randomized repetitions. |
| [transfer](transfer.csv), [lexical](lexical.csv) | Name partitions and lexical restrictions. Weight fold values by eligible anchor count. Landmark orientation uses two preferred terms. |
| [depth](depth.csv), [stability](stability.csv) | Rank correlations and projector overlaps. Five-fold training sets overlap, unlike the split-half experiment. |
| [rectangles](rectangles.csv), [obstruction](obstruction.csv), [noise](noise.csv) | Crossed label summaries, chord-distance quantiles and repeated-cell energy correction. Rectangles reuse titles. A negative adjusted estimate is retained. |
| [ir](ir.csv), [paired](ir_paired.csv), [per-query](ir_queries.csv.gz) | Fixed frames, paired differences and test measurements. “flat” as a frame uses identifiers. “flat64” as a variant uses Euclidean distance. “boost384” doubles squared weight within the selected span before cosine normalization. |
| [shared development](shared_dev.csv), [shared test](shared.csv), [per-query](shared_queries.csv.gz) | Shared dimension k. Columns pca and tree are paired nDCG differences against the respective cosine controls. With k = 64 the mixed and Euclidean distances coincide. |
| [query development](route_dev.csv), [query test](route.csv) | Query-only score updates. Zero strength leaves original cosine unchanged. |

All top-ten occurrence statistics count how often a title enters the top ten. The columns skew or hub report skewness, peak reports the maximum count and bytes counts only stored document coordinates. Query bootstraps hold fitted maps fixed. No multiplicity adjustment is applied.

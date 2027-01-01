# Hyperbolic Retrieval

How much geometry must a compressed embedding retain to retrieve the right documents? These four studies examine different parts of that question, from random projection to the geometry of the original text representation.

| Research question | Method and paper | Experiments |
| --- | --- | --- |
| **1. Spectral projection** — Which directions should a random projection keep? | [Spectral RAP](hyperbolic-ahp/symmetric-rap/spectrum/README.md) · [Study PDF](hyperbolic-ahp/symmetric-rap/Hyperbolic_RAP_Study.pdf) | [Held-out runs](hyperbolic-ahp/symmetric-rap/spectrum/holdout.csv) · [Exponent selection](hyperbolic-ahp/symmetric-rap/exponent/) |
| **2. Asymmetric retrieval** — Can documents and queries use different maps to preserve rankings? | [AHP](hyperbolic-ahp/README.md) · [Paper PDF](hyperbolic-ahp/AHP.pdf) | [Synthetic tests](hyperbolic-ahp/experiment/) · [RAGBench](hyperbolic-ahp/ragbench/) · [Random projections](hyperbolic-ahp/ragbench/random_charts/) |
| **3. Low-rank approximation** — How much does the unit diagonal constraint cost in a Lorentz Gram matrix? | [Lorentz low rank](Lorentz-Low-Rank/README.md) · [Paper PDF](Lorentz-Low-Rank/paper/main.pdf) | [Metrics](Lorentz-Low-Rank/results/metrics.csv) · [Query study](Lorentz-Low-Rank/paper/query.pdf) · [Population optimum](Lorentz-Population/README.md) |
| **4. Retrieval geometry** — Do separate radial coordinates help text retrieval? | [Beyond Hyperbolic RAG](Beyond-Hyperbolic-RAG/README.md) · [Paper PDF](Beyond-Hyperbolic-RAG/paper/main.pdf) | [Results](Beyond-Hyperbolic-RAG/results/summary.csv) · [Semantic axes study](Beyond-Hyperbolic-RAG/paper/axes.pdf) · [Semantic transport and holonomy](Beyond-Hyperbolic-RAG/transport/README.md) · [Commuting edits](Beyond-Hyperbolic-RAG/edits/README.md) · [Interaction order and retrieval](Beyond-Hyperbolic-RAG/orders/README.md) · [Data sources](Beyond-Hyperbolic-RAG/REFERENCES.md) |

## Population optima for Lorentz compression

The [population study](Lorentz-Population/README.md) solves the free-radius problem for independent radii and uniform directions. It also tests a spectral split on frozen embeddings. See the [proofs](Lorentz-Population/paper/isotropic.pdf) and [paired results](Lorentz-Population/results/isotropic/residual_summary.csv).

## Shared 16-dimensional retrieval

The [shared-space experiment](studies/shared16/README.md) compares two query maps on the same compressed document collection. On RAGBench with Potion, changing only the query map raised top-10 overlap from 47.21% to 53.02% while labeled Recall@10 fell from 49.18% to 44.31%. Both use the same document embedding, with 5.80% mean absolute relative distance error on sampled document pairs. See the [derivations](studies/shared16/THEORY.md) and [paired results](studies/shared16/results/dual_summary.csv).

A [fixed-cost random matrix construction](studies/shared16/direct/README.md) uses spectral allocation and one optional least-squares correction. On the same 12 Potion collections, the corrected version reduced total matrix construction time from 3,706 to 395 ms. Mean distance error rose from 5.80% to 5.83%, and labeled recall fell from 49.18% to 48.38%. [Theory and bounds](studies/shared16/direct/THEORY.md) cover angular Gram loss.

## Reading the results

Start with [symmetric projection](hyperbolic-ahp/symmetric-rap/README.md) for a common map, or [asymmetric retrieval](hyperbolic-ahp/README.md) for a fixed corpus and incoming queries. The [low-rank study](Lorentz-Low-Rank/) works directly with pairwise geometry. The [text retrieval study](Beyond-Hyperbolic-RAG/) examines how pooling and the choice of space affect relevance.

Three measurements answer different questions.

- **Distance error** measures how far projected distances move from the originals.
- **Neighbor overlap** counts how many original neighbors remain in the compressed top *k*.
- **Relevance recall** counts how many labeled relevant documents the system retrieves.

The studies use different corpora, dimension budgets and evaluation protocols. Compare methods within a matched experiment.

## Reproducing an experiment

Clone this repository once. Each project includes its own files and relative paths. No submodules are required.

```sh
git clone https://github.com/person0723/Hyperbolic-Retrieval.git
cd Hyperbolic-Retrieval
```

Choose a project directory and follow its README from there. Use separate environments for the individual projects. Download any external datasets or model weights as described in the relevant study.

## Provenance

The repository owner proposed the research directions. AI assisted with derivations, implementation, experiments and writing. These are independent research notes.

This repository is the active home for all four studies. Submit changes directly to the relevant project directory here. The three original repositories are archived and remain available for reference. [Source revisions](SOURCES.md) lists the commits imported from each archive.

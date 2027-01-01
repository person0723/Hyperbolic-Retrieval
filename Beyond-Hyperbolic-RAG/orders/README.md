# Study V · Does interaction energy predict retrieval?

[Paper (9 pages)](paper/main.pdf) · [Source](paper/main.tex) · [Data tables](results/) · [Previous study](../edits/README.md)

**Who owns what?** Swapping the objects in “Alice owns the hat. Bob owns the book.” preserves the words. Averaging the two possible display orders leaves two codes $m+b$ and $m-b$. The difference depends entirely on a small interaction. This study tests the consequences for choosing geometric factors and compressing a retriever.

The repository owner proposed the research question. AI assisted with the literature review, proofs, implementation, experiments and writing. This is an independent research report with no claim of publication or affiliation.

## What changed

* We extend the [two-slot relabeling calculation](../edits/paper/main.pdf) to any finite number of factors and shared wordings. Each independent contrast block costs the product of its slot dimensions minus one per slot, i.e. $\prod_{i\in S}(n_i-1)$.
* On the first ownership grid, main effects explain 96.82% of centered variation averaged over wordings. After averaging displays they leave a tie on **every** assignment. All terms containing both order bits together account for only 0.0303% of centered energy. Coding the assignment explicitly shifts the joint-decision curve down one order with identical texts. This is an obstacle to inferring semantic factors from distances alone.
* On an independent five-attribute sport grid, first-order truncation raises cross-wording top-one recall from 92.34% to 95.42%. Both grid tests use all cells and known slot labels. They are diagnostics.
* We derive a low-rank bilinear score with a penalty on query midpoint leakage. The validation-selected rank is one. We then test whether restricting its use to near-duplicate document pairs protects ordinary retrieval.

![Interaction order and reindexing](figures/order.png)

## Real paired retrieval

All 1,383 [NevIR](https://aclanthology.org/2024.eacl-long.139/) test pairs. **Strict** requires both queries independently to rank their designated document first among the two. **Joint** imposes a bijection and uses both queries at once. The last column uses an exploratory gallery of 2,087 unique test document vectors, with only the designated positive counted for each query.

| Scoring rule | Strict | Individual | Joint | Gallery nDCG@10 |
|---|---:|---:|---:|---:|
| Frozen cosine | 7.09% | 52.35% | 60.77% | .5659 |
| Supervised rank one | 26.68% | 56.65% | 57.95% | .0043 |
| Cosine with local swaps | 16.20% | 53.44% | 55.71% | .5699 |

For tie-free decisions, strict accuracy equals half the rate of choosing opposite documents plus individual accuracy minus one half. Of the 19.60 percentage point strict gain, 15.29 points come from giving opposite answers more often. Both-wrong predictions also increase. A rank-one score has at most two strict orderings over an entire collection.

![Decision decomposition and clustered uncertainty](figures/pair.png)

The post-hoc local variant uses mutual nearest document pairs above the fifth percentile of training pair cosine. It can exchange the two cosine scores, preserving their multiset. The 95% cluster bootstrap interval for the expanded-gallery nDCG@10 change is [−.00120, +.00932]. The global rank-one score also fails on BEIR. Local swaps leave all 623 BEIR top tens unchanged (title-only SciFact .5644 and NFCorpus .2884). Few links qualify. There is **no established general retrieval gain**.

## Reproduction

Run from the [parent project](../README.md), with Python and the dependencies of Study IV.

```bash
python -m pip install -r edits/requirements.txt
python -m unittest orders.test_orders
python -m orders.verify
python -m orders.plot
```

The three Python commands need no model downloads. They run algebraic tests, recompute aggregate metrics from released data and render both plots. For the full experiment, use a clean checkout and run

```bash
ORDER_JOBS=3 bash orders/run.sh
(cd orders/paper && pdflatex main.tex && pdflatex main.tex)
```

The full run downloads the [parent inputs](../experiments/inputs.sha256) and [pinned NevIR JSONL](https://huggingface.co/datasets/orionweller/NevIR/tree/6263585072ce3b435ed09658613553fbf4e74184), checks SHA-256, and uses the [local NumPy encoder](../edits/encode.py) with frozen FP32 MiniLM weights. It reuses existing title and NevIR batch caches under the parent data directory. Begin with an empty data directory after changing model, tokenizer, source or batching. CPU timing, floating point near ties and bases of degenerate eigenspaces can vary. The paper uses TeX Live. No raw NevIR records or annotator identifiers are redistributed.

## Reading the outputs

| Question | Scripts | Key outputs |
|---|---|---|
| What varies across 12,288 controlled sentences? | [grids](grids.py), [spectrum](spectrum.py) | [Design](results/design.json), [subset energies](results/subsets.csv), [budgets](results/budgets.csv), [assignment](results/binding_energy.csv) |
| Which terms affect decisions? | [binding](binding.py), [sport](sport.py) | [Order means](results/order_mean.csv), [held-out words](results/binding_rank.csv), [sport](results/sport.csv) |
| What survives rank reduction? | [paired](paired.py), [negative](negative.py), [balance](balance.py) | [Baselines](results/nevir_selected.csv), [validation grid](results/balance_validation.csv), [test sweep](results/balance_test.csv) |
| How much is opposite choice? | [decompose](decompose.py), [cue](cue.py) | [Decomposition](results/decomposition.csv), [marker check](results/cue.csv) |
| Does it transfer? | [transfer](transfer.py), [local](local.py), [clusters](clusters.py) | [BEIR](results/transfer.csv), [gallery](results/local.csv), [pair outcomes](results/local_pairs.csv), [primary intervals](results/cluster_ci.csv) |

Subset IDs concatenate one-based slot numbers in design order. Wording and row IDs start at zero. Order means pool energy across wordings, while the layer summaries average per-wording fractions. Gzipped decision files contain two signed correct-minus-wrong margins per row. Strict ties fail. Other paired rates award half credit for ties within 1e−12. Primary intervals use 10,000 resamples of 698 shared-text components. Simpler row resampling in exploratory sweeps is a sensitivity check. The 1,376 test rows unconnected to other splits are summarized separately in the clean-delta column.

Transfer timing measures a single preprojected dot-product lookup plus stable full sort over 100 queries after five warmups. Index bytes count only float64 document codes. Training and projection storage differ between methods. Projection widths are matched within the sweep. Random uses one fixed draw. The supervised bilinear score has separate query and document factors and a larger validation grid. These results concern one frozen encoder and retrieval only. They do not compare with fully trained HypRAG or establish that any particular manifold is intrinsic to language.

The [paper](paper/main.pdf) describes the proof assumptions, original experiments and related work, including [prior analysis of preference versus position](https://arxiv.org/abs/2610.26260). See also the [project references](../REFERENCES.md).

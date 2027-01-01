# Reading notes and provenance

These notes identify the particular result or modeling choice used in this project. The mathematical comparison of pooling operators concerns the formulas in arXiv v2.

## Representation and retrieval

1. H. Madhu, N. Bui, A. Maatouk, L. Tassiulas, S. Krishnaswamy, M. Yang, S. Ganguly, K. Srinivasan and R. Ying. [HypRAG](https://arxiv.org/pdf/2602.07739v2), ICML 2026, [PMLR 306](https://proceedings.mlr.press/v306/madhu26a.html), 85524–85547. See Definitions 4.1–4.4, Section 4.3, Theorems 4.6–4.7 and Appendix A.5 for the convention tested here. Section 4.4 explains why repeating the pooling rule alone does not reproduce HyTE training.
2. A. Gu, F. Sala, B. Gunel and C. Ré. [Learning Mixed-Curvature Representations in Product Spaces](https://openreview.net/forum?id=HJxeWnCcF7), ICLR 2019. The product metric and graph-based signature selection motivate comparing independent factor paths. Their factors can be learned. Ours are fixed.
3. K. Grover, H. Zeng, Y. Xia, C. Faloutsos and G. J. Gordon. [Text Has Curvature](https://proceedings.mlr.press/v306/grover26b.html), ICML 2026, PMLR 306, 36868–36904. Texture studies directional context interactions via transport, with an application to deciding when to retrieve. Our graph diagnostics do not reproduce Texture.
4. M. Nickel and D. Kiela. [Poincaré Embeddings for Learning Hierarchical Representations](https://arxiv.org/abs/1705.08039), NeurIPS 2017, and [Learning Continuous Hierarchies in the Lorentz Model of Hyperbolic Geometry](https://proceedings.mlr.press/v80/nickel18a.html), ICML 2018. Learned hierarchy and lexical relations provide a motivation for our WordNet control.
5. O.-E. Ganea, G. Bécigneul and T. Hofmann. [Hyperbolic Neural Networks](https://arxiv.org/abs/1805.09112), NeurIPS 2018. Exponential maps and tangent operations in geometric architectures.
6. M. T. Law et al. [Lorentzian Distance Learning for Hyperbolic Representations](https://proceedings.mlr.press/v97/law19a.html), ICML 2019. A closed-form Lorentz centroid under an ambient loss precedes our additional scalar regularizer.
7. N. He et al. [HELM](https://arxiv.org/abs/2505.24722). Learned curvature experts during pretraining are a distinct intervention from frozen scoring.
8. A. Chakrabarti. [Real-Time Hybrid Retrieval in Hyperbolic Space for Retrieval-Augmented Generation on Edge Devices](https://arxiv.org/abs/2608.01450). Related hybrid approach with lexical retrieval and a learned mapping. No cross-paper scores are pooled here.
9. A. Lee, M. Weber, F. Viégas and M. Wattenberg. [Shared Global and Local Geometry of Language Model Embeddings](https://arxiv.org/abs/2503.21073). Local dimensions and shared token geometry motivate reporting a distribution of neighborhood measurements.
10. P. Chourasia, S. Ali, M. Patterson and A. Zelikovsky. [Uncovering Hierarchical Structure in LLM Embeddings Using Geometric and Topological Measures](https://arxiv.org/abs/2512.20926). Complementary hierarchy diagnostics motivate checking hyperbolicity against a concentration null.

## Geometry and diagnostics

11. F. López, B. Pozzetti, S. Trettel, M. Strube and A. Wienhard. [Symmetric Spaces for Graph Embeddings](https://proceedings.mlr.press/v139/lopez21a.html), ICML 2021, and [Vector-valued Distance and Gyrocalculus on the Space of Symmetric Positive Definite Matrices](https://proceedings.neurips.cc/paper_files/paper/2021/file/98c39996bf1543e974747a2549b3107c-Paper.pdf), NeurIPS 2021. Cartan vectors, flat subspaces and metric choice.
12. B. Nica and J. Špakula. [Strong Hyperbolicity](https://arxiv.org/abs/1408.0250), Groups, Geometry, and Dynamics 10 (2016), 951–964. The CAT(−1) bound gives the four-point obstruction at a specified length scale.
13. M. Keller-Ressel and S. Nargang. [Hydra](https://arxiv.org/abs/1903.08977). Spectral hyperbolic strain minimization. We use only the positive-spectrum obstruction with the diagonal and rank constraints relaxed.
14. Y. Ollivier. [Ricci Curvature of Markov Chains on Metric Spaces](https://arxiv.org/abs/math/0701886), Journal of Functional Analysis 256 (2009), 810–864. Our explicit transition kernel uses no holding probability.
15. E. Levina and P. Bickel. [Maximum Likelihood Estimation of Intrinsic Dimension](https://proceedings.neurips.cc/paper_files/paper/2004/file/74934548253bcab8490ebd74afed7031-Paper.pdf), NeurIPS 2004. We use the local inverse log-spacing statistic with k−2 correction.
16. M. Kusner, Y. Sun, N. Kolkin and K. Weinberger. [From Word Embeddings to Document Distances](https://proceedings.mlr.press/v37/kusnerb15.html), ICML 2015. Transport over bags of words is a relevant alternative for multimodal documents.
17. C. Sun, H. Yan, X. Qiu and X. Huang. [Gaussian Word Embedding with a Wasserstein Distance Loss](https://arxiv.org/abs/1808.07016). Distribution-valued representations provide a second connection to positive definite matrices.

## Artifacts used

18. N. Thakur et al. [BEIR](https://arxiv.org/abs/2104.08663), NeurIPS Datasets and Benchmarks 2021. We use the corpus, query and official test qrel files from [SciFact](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) and [NFCorpus](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip). See also D. Wadden et al., [Fact or Fiction](https://arxiv.org/abs/2004.14974), EMNLP 2020, and V. Boteva et al., [A Full-Text Learning to Rank Dataset for Medical Information Retrieval](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/), ECIR 2016.
19. Princeton University. [WordNet 3.0](https://wordnet.princeton.edu/), distributed as an [NLTK archive](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip). The download includes the WordNet license. We publish aggregate measurements only.
20. Sentence Transformers. [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [pinned tree](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). We run the FP32 ONNX graph on CPU and extract the final token states.

The fetch script verifies all five input files against [SHA-256 digests](experiments/inputs.sha256). No benchmark text, WordNet definitions or model weights are vendored. Each upstream resource retains its own terms.

## Semantic roles and product geometry

21. U.S. National Library of Medicine. [MeSH Tree Structures](https://www.nlm.nih.gov/mesh/intro_trees.html) and [2025 ASCII descriptors](https://nlmpubs.nlm.nih.gov/projects/mesh/2025/asciimesh/d2025.bin). The hierarchy uses all tree placements within each selected branch. See [terms](https://www.nlm.nih.gov/databases/download/terms_and_conditions_mesh.html).
22. U.S. National Library of Medicine. [PubMed](https://pubmed.ncbi.nlm.nih.gov/) and [Entrez E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25501/). The follow-up supplies a [frozen identifier table](results/facets/annotations.tsv) joined to NFCorpus, with no abstracts or titles. Current indexing may differ. NLM does not endorse the project.
23. E. Barshan, A. Ghodsi, Z. Azimifar and M. Zolghadri Jahromi. [Supervised principal component analysis](https://doi.org/10.1016/j.patcog.2010.12.015), Pattern Recognition 44 (2011), 1357–1371. Label-dependent spectral directions motivate our group kernels.
24. A. Abid et al. [Contrastive Principal Component Analysis](https://arxiv.org/abs/1709.06716), 2017. Our difference operator uses two trace-normalized scatters on the same documents.
25. M. Hellmuth et al. [Partial Star Products](https://arxiv.org/abs/1303.6803), 2013. Local graph products motivate checking crossed relations. Our distances are measured on labeled corners and we do not run a graph factorization algorithm.

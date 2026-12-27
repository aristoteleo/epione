<!-- Banner -->
<p align="center">
  <img src="https://github.com/aristoteleo/epione/blob/main/epione_guide/_static/logo.png" alt="Epione Logo" width="400"/>
</p>

<div align="center">

# Epione

***Generative Cartography of Single-Cell Epigenomes***

**A Python framework for single-cell epigenomic analysis**

[![][github-release-shield]][github-release-link]
[![][python-shield]][python-link]
[![][license-shield]][license-link]<br/>
[![][github-contributors-shield]][github-contributors-link]
[![][github-forks-shield]][github-forks-link]
[![][github-stars-shield]][github-stars-link]
[![][github-issues-shield]][github-issues-link]<br>

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Status: Early Development](https://img.shields.io/badge/Status-Early%20Development-orange.svg)]()
[![Single-Cell](https://img.shields.io/badge/Single--Cell-Epigenomics-purple.svg)]()

</div>

## What is Epione?

**Epione** is a Python framework for single-cell and spatial epigenomics. Named after the Greek goddess
of soothing, it carries one analysis chain from raw reads to regulatory inference, and a set of sequence
models that predict chromatin from DNA and cell state.

Established methods are ported into Python rather than wrapped: Harmony, chromVAR, ArchR's gene scores,
imputation and trajectories, Cicero, HINT-ATAC, TOBIAS, PRINT, SCENIC+, Pando, epiAneufinder and others
run in one environment, on `AnnData`, against the numbers their original implementations produce.

## Skills for Codex and Claude Code

Start a new session in this checkout. Codex reads [.agents/skills](.agents/skills)
and Claude Code uses the same six folders through [.claude/skills](.claude/skills).
Use a checkout with symlink support. If links are unavailable, copy the six
skill directories into a local Claude Code skills directory instead.
The skills use the repository's notebooks and Python source, so keep the
checkout available even if you install the package separately.

| Workflow | Codex | Claude Code |
| --- | --- | --- |
| Single-cell ATAC QC, peaks and clustering | `$epione-atac` | `/epione-atac` |
| Bulk ATAC, ChIP-seq and CUT&RUN | `$epione-bulk` | `/epione-bulk` |
| Bulk and single-cell Hi-C | `$epione-hic` | `/epione-hic` |
| Footprints, TF activity and regulatory networks | `$epione-regulation` | `/epione-regulation` |
| Multiome, spatial domains and translation | `$epione-multiome` | `/epione-multiome` |
| Sequence models, variant effects and ACESO | `$epione-models` | `/epione-models` |

Example requests

> $epione-hic I have a raw .scool and cell type labels. Write a script to compare compartments across groups using a shared model.

> /epione-atac Adapt the preprocessing tutorial to my fragments.tsv.gz and hg38 GTF. Show the QC plots before choosing thresholds.

The guide helper needs only Python 3.10+ and reads source without importing
Epione, executing cells or printing saved outputs. Use bare definition names
for API lookup. It lists all matching top-level functions and classes, so
check the relevant package exports for aliases. Running analyses requires
the dependencies and data for the selected workflow.

```bash
python scripts/epione_guide.py tutorial
python scripts/epione_guide.py tutorial single/sc_hic_loop
python scripts/epione_guide.py tutorial single/sc_hic_loop 4-5
python scripts/epione_guide.py api call_loops
```

## Installation

```bash
pip install epione
```

Optional features pull their own dependencies, so the base install stays small:

```bash
pip install "epione[motif]"        # motif matching, chromVAR, logos
pip install "epione[footprint]"    # footprinting (PRINT, HINT-ATAC, TOBIAS)
pip install "epione[diffexp]"      # differential accessibility with edgeR/DESeq2 parity
pip install "epione[hic]"          # Hi-C matrices, balancing, contacts
pip install "epione[seq2print]"    # sequence models with pretrained weights
pip install "epione[upstream]"     # FASTQ to fragments
```

Development install:

```bash
git clone https://github.com/aristoteleo/epione.git
cd epione && pip install -e ".[test]"
```

## Quick start

```python
import epione as epi

adata = epi.datasets.pbmc10k_multiome_atac()      # fragments with cell types

epi.pp.qc(adata)                                   # TSS enrichment, nucleosome signal, depth
epi.pp.bayes_doublets(adata)                       # Bayesian doublet inference
epi.tl.iterative_lsi(adata)                        # ArchR-style iterative LSI
epi.tl.harmony(adata, batch_key="sample")          # batch correction (port of R harmony 1.2.4)
epi.tl.clusters(adata, method="leiden")
epi.tl.umap(adata)                                 # device="cuda" for the GPU path
epi.pl.embedding(adata, color="cell_type")

epi.tl.add_gene_score_matrix(adata)                # ArchR gene scores
epi.tl.find_marker_features(adata, groupby="cell_type")
epi.tl.add_motif_matrix(adata)
epi.tl.compute_deviations(adata)                   # chromVAR
epi.tl.peak_to_gene(adata)                         # enhancer-gene links
```

## What is in the package

| | |
|---|---|
| **Upstream** | FASTQ to fragments (bowtie2, bwa-mem2, samtools, MACS2), barcode correction, bigwig |
| **Preprocessing** | fragment import, tile and peak matrices, QC, doublets (Bayesian, Scrublet, AMULET, scDblFinder, ArchR) |
| **Dimensionality reduction** | LSI, iterative LSI, BiRMT/BiRMT-2 for sparse binary data, Harmony, optimal-transport batch correction |
| **Clustering and embedding** | Leiden, Louvain (R igraph port), k-means, hierarchical; UMAP, t-SNE, diffusion maps |
| **Gene-level** | gene scores, marker features, MAGIC imputation, module scores, label transfer from scRNA-seq |
| **Regulatory** | peak calling, motif enrichment, chromVAR deviations, TF activity and occupancy, footprinting (PRINT, HINT-ATAC, TOBIAS), co-accessibility, peak-to-gene links |
| **Networks** | SCENIC+ enhancer-driven GRNs, Pando |
| **Spatial** | spatial neighbours, domains and Moran's I; SpatialGlue, INSTINCT, PRAGA, SpaMosaic, MISO, COSMOS, AEGLE, CANDIES, PRESENT |
| **3D genome** | Hi-C and single-cell Hi-C, contacts, Higashi |
| **Copy number** | CNV calling from scATAC (epiAneufinder port) |
| **Multiomics** | WNN, joint embeddings, RNA-to-ATAC translation (BABEL, scButterfly, scPair, JAMIE, multiDGD) |
| **Sequence models** | ACESO, scBasset, PeakVI, ChromBPNet, gReLU, scooby, seq2PRINT, with a checkpoint registry |
| **GPU** | `device="cuda"` or `backend="rapids"` for LSI, UMAP, topic modelling and motif scanning |

## Documentation

Guide and API reference: `epione_guide/`. Tutorials cover the chain from fragments to regulatory
networks, the footprinting and sequence-model paths, and the spatial methods.

## Development status

The package is in active development and the API may still change between minor versions. The changelog
records what each release adds: `epione_guide/changelog.md`.

## Contributing

This project is in early development. We welcome:

- Feature suggestions and feedback
- Bug reports and issues
- Documentation improvements
- Code contributions

## License

This project is [GPL 3.0](./LICENSE) licensed.

---

**Built for the single-cell epigenomics community**

<!-- Links -->
[github-contributors-link]: https://github.com/aristoteleo/epione/graphs/contributors
[github-contributors-shield]: https://img.shields.io/github/contributors/aristoteleo/epione?color=c4f042&labelColor=black&style=flat-square
[github-forks-link]: https://github.com/aristoteleo/epione/network/members
[github-forks-shield]: https://img.shields.io/github/forks/aristoteleo/epione?color=8ae8ff&labelColor=black&style=flat-square
[github-issues-link]: https://github.com/aristoteleo/epione/issues
[github-issues-shield]: https://img.shields.io/github/issues/aristoteleo/epione?color=ff80eb&labelColor=black&style=flat-square
[github-license-link]: https://github.com/aristoteleo/epione/blob/main/LICENSE
[github-release-link]: https://github.com/aristoteleo/epione/releases
[github-release-shield]: https://img.shields.io/github/v/release/aristoteleo/epione?color=369eff&labelColor=black&logo=github&style=flat-square
[github-stars-link]: https://github.com/aristoteleo/epione/network/stargazers
[github-stars-shield]: https://img.shields.io/github/stars/aristoteleo/epione?color=ffcb47&labelColor=black&style=flat-square

[python-link]: https://www.python.org/
[python-shield]: https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white&style=flat-square
[license-link]: https://github.com/aristoteleo/epione/blob/main/LICENSE
[license-shield]: https://img.shields.io/badge/license-GPL%203.0-white?labelColor=black&style=flat-square

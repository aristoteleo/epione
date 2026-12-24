# Changelog

All notable changes to this project will be documented in this file.

The format roughly follows Keep a Changelog.


## Unreleased

### Added
- `epione.models.aceso._released`: where the Zenodo model archive is (`released_weights_dir`), what
  is in it (`released_table`), whether its bytes are the published ones (`verify_released_weights`)
  and how to load a checkpoint (`released_checkpoint`, `load_released_encoder`,
  `load_released_decoder`), with the mouse checkpoint names as constants. Nothing downloads: the
  archive is unpacked and pointed at with `$ACESO_WEIGHTS`.
- The ACESO v1 tutorial reads the released weights rather than paths inside the analysis tree, so a
  reader with the archive can reproduce its figures.



## 0.1.0 — 2026-12-20

First release on PyPI (`pip install epione`).

### Added
- seq2PRINT motif effects: `epi.models.seq2print.delta_effects` (scPrinter's `seq2print_delta`: plant a
  motif's consensus in background sequences and average the change in predicted footprints at every
  size, in -log10 p, and in log coverage), `plant_motif`, `zscore2pval`, and `Seq2PRINT.collapse(state)`
  (a LoRA model folded to one cell state, scPrinter's `collapse`).
- `epi.pl.plot_seqlogo` / `pfm_information`: dependency-free sequence logos for attribution tracks and
  motif PFMs.
- seq2PRINT sequence TF binding scores: `epi.models.seq2print.tf_binding` (scPrinter's
  `seq_tfbs_seq2print`: DeepLIFT/SHAP attributions of the coverage and TF-footprint outputs, through
  gReLU, read by scPrinter's published TF-binding networks, now in the model registry as
  `seq2print_tfbs_count` / `seq2print_tfbs_footprint`), `TFBindingTracks.site_scores`,
  `one_hot_regions`.
- gReLU bridge: seq2PRINT head `footprint_tf` (scPrinter's footprint attribution target);
  `epi.models.grelu.modisco` (TF-MoDISco patterns from saved attributions, named by TOMTOM);
  `attributions` accepts one-hot numpy arrays, unknown bases and `batch_size`.
- `epi.datasets.pbmc10k_multiome_atac`: 10x PBMC 10k Multiome fragments with Seurat-WNN cell types.
- Tutorials: `t_seq2print` rewritten on PBMC cell types (bulk model, LoRA per cell type, TF binding at
  marker promoters and per TF across cell types, after scPrinter's PBMC tutorial); new
  `t_sequence_attribution` (attributions and TF-MoDISco motifs for ChromBPNet and seq2PRINT states);
  `t_print_footprint` and `t_tf_binding` rewritten on PBMC cell types (the K562 ChIP-seq
  evaluation of the occupancy score is now `tests/parity/tf_binding/`). Validation and parity
  cells of the PRINT, seq2PRINT, ChromBPNet, scooby and gReLU tutorials moved to
  `tests/parity/<tool>/`.
- ACESO training, both published generations, in `epione.models.aceso`. v1 (one reference multiome):
  `V1EncoderConfig` / `train_v1_encoder` — scGPT distilled onto the EpiAgent chromatin state with
  mixed gene panels and depth thinning — and `V1DecoderConfig` / `train_v1_decoder` — AlphaGenome or
  Borzoi trunk, linear per-cell read-out, with the specificity, within-type, classifier-free-guidance
  and axis-contrast terms. v2 (a 2,038,905-nucleus human corpus): `StoreConfig` /
  `build_training_store` / `TrainingStore` for the store contract, `V2EncoderConfig` /
  `train_v2_encoder` for the two-view encoder (subset plus wide stop-gradient teacher), and
  `V2DecoderConfig` / `train_v2_decoder` for the joint 32 bp ATAC and per-gene RNA heads. Supporting
  inputs: `build_axes` / `AXES` (named within-type RNA axes with a tissue mask), `build_exon_masks` /
  `ExonMasks` (exonic pooling domains for the RNA head), `site_path` / `require_sites` /
  `register_site` (external resources resolved by existence and checked before a GPU is taken).
  Both trainers keep their command-line form: `python -m epione.models.aceso._v2_decoder --out ...`,
  `torchrun --standalone --nproc_per_node=4 -m epione.models.aceso._v2_encoder ...`.
- `epione.models.aceso` figures in the paper's typography (12 pt text, 13 pt titles, one font name in
  the SVG): `paper_style`, `plot_tracks` (measured and predicted profiles over a locus with the
  elements and the gene model), `plot_benchmark`, `plot_panel_size`, `plot_state_embedding`,
  `plot_training_curve`, `read_training_log`, `save_figure`, `PALETTE`, `celltype_colors`.
- Tutorials `t_aceso` (v1 end to end) and `t_aceso_corpus` (v2: the store, the axes, the two heads).
- `epi.pl.add_arrow` (now exported) draws small corner coordinate arrows ("UMAP 1 →", "UMAP 2 ↑") in axes
  coordinates: equal physical length on both axes whatever the data range, labels from the basis and plotted
  components (UMAP, t-SNE, PC, LSI, BiRMT, ...), `loc` = any corner (arrows always point to +x/+y), `length`, `lw`,
  `color`, `pad`. `epi.pl.embedding` / `umap` take `arrow_kwds` to style them.

### Changed
- `frameon='small'` (the default of `epi.pl.embedding` / `umap`) uses the new corner arrows instead of filled
  data-coordinate arrows; `frameon=False` now draws no frame and no arrows (it used to draw arrows too);
  `frameon=True` axis labels read "UMAP 1" instead of "X_umap1".

- Single-cell Hi-C compartments from raw contacts (`epi.single.hic`): `cpg_ratio`, `contacts_to_scool`,
  `load_contact_tables`, `compartment_scores` (scHiCluster single-cell score), `merge_cells` (raw
  pseudobulks, `cis_only=`), and the Human Cell Epigenome Atlas recipe `compartment_model` →
  `project_compartments` / `compartment_saddle` / `oe_correlation`. scHiCluster outputs are reproduced
  exactly and HCEA's published model and 35 major-type scores to ≤ 1e-13
  (`tests/parity/schicluster_compartment`).
- `epi.bulk.hic.differential_compartments` / `dchic_analyze`: dcHiC's `dchicf.r --pcatype analyze` in
  Python, with `robust::covRob` (OGK, Donoho–Stahel and MCD branches, drawing from an emulation of R's
  random-number stream), `limma::normalizeQuantiles` and R's rounding; matches R on HCEA's 35 types,
  on three types and on six types (p-values ≤ 1e-8 relative, identical padj < 0.1 sets). IHW (used
  with replicates) raises `NotImplementedError`.
- Contact decay (`epi.single.hic`): `contact_decay` (scHiCluster `contact-distance`), `decay_ratio`
  (short/long ratio), `compartment_contact_hist`, `quantile_normalize`; identical to HCEA's published
  decay histograms (`tests/parity/schicluster_decay`).
- `epi.single.hic.embedding(method="schicluster")`: scHiCluster's `hicluster embedding` (per-chromosome
  band SVD, then SVD of the concatenation; `norm_sig=`). Band matrices identical to scHiCluster, final
  embedding within scHiCluster's own run-to-run variation (`tests/parity/schicluster_embedding`).
- `impute_cells(resolution=, window_size=, step_size=)`: cells loaded with `load_contact_tables` are
  imputed straight from raw contacts at any resolution, as `hicluster impute-cell` with a contact file.
- `impute_cells(accelerate=True)`: a faster implementation of scHiCluster's `impute_chromosome` (numba
  Gaussian, direct sparse kernels, one dense window accumulator). Per cell, single-threaded: about 3x at
  10 kb (30 Mb windows), 2.2x at 25 kb and 1.3-1.6x at 100 kb (whole chromosomes); equal to scHiCluster
  up to float32 rounding.
- `impute_cells(output='cool')` (new default): one imputed `<cell>.cool` per cell in scHiCluster's format
  (upper triangle within `output_dist`, float32 `count`), identical to `hicluster` `aggregate-chromosomes`
  output and readable by cooler, HiGlass and scHiCluster's commands. Memory and size scale with the
  stored band (10 kb: about 1.2 GB per worker instead of about 9 GB per cell). `output='npz'` keeps the
  dense per-chromosome arrays. `embedding`, `scgad_score`, `cell_celltype_correlation` and the contact
  plots read both.
- Chromatin loops (`epi.single.hic`): `call_loops` (scHiCluster loop calling from imputed `.cool` cells),
  and the Human Cell Epigenome Atlas differential-loop analysis: `merge_loops`, `loop_anova` (per-pixel
  ANOVA of Q / E / T across groups), `loop_values`, `differential_loops` (F-test p / FDR, atlas
  selection), `specific_loops`, `loop_apa`. They reproduce the atlas's analysis of its 35 major types
  (`tests/parity/schicluster_loop`).
- `epi.single.hic.gene_score`: scHiCluster's `hicluster gene-score --mode raw` (contacts inside each gene
  body) from contact tables, with `min_pos_dist=` to drop short contacts; identical to scHiCluster's
  `gene_score_raw`.
- Tutorials `t_sc_hic_compartment` and `t_sc_hic_decay` (13,166 HCEA snm3C-seq cells, six haematopoietic
  major types), `t_sc_hic_embedding` (6,000 of them), `t_sc_hic_loop` (differential loops of the
  six types), and a rebuilt Droplet Hi-C case study (Fig 1d
  by gene scores co-embedded with snRNA-seq through `epi.tl.integrate(method='cca')`).

### Fixed
- `epi.bulk.hic.insulation` with cooler 0.12: `ignore_diags` is read from the balancing weights'
  attributes by epione (cooltools 0.7.1 used `Cooler._load_attrs`, which cooler 0.12 removed, and
  reported the value as missing).
- `impute_cells` wrote empty matrices with scHiCluster ≥ 1.3, which saves `.npz` instead of HDF; failures
  were silenced. It now reads both formats and warns when a cell fails.
- `epi.pl` contact plots: `title=''` hides the default title.
- `from epione.single import hic` (and `epi.single` before `epi.pl`) no longer fails with a circular
  import between `epione.utils` and `epione.single.atac`.
- `epi.tl.e2g_links`, `epi.tl.e2g_features`, `epi.tl.count_insertions` (Tn5 insertions in arbitrary
  intervals from fragment files), `epi.tl.contact_links`, `epi.tl.contact_gene_score`,
  `epi.tl.fit_contact_gamma`, `epi.tl.powerlaw_contact`.
- `epi.tl.umap(device="cuda")`: the spectral initialisation (torch LOBPCG) and the SGD epochs
  (cuML-style parallel updates) run on the GPU, with umap-learn's own graph pruning and schedule
  (1M cells: 36 s vs 21 min on the CPU).
- `epi.tl.add_gene_score_matrix(out_of_core="auto")`: an output larger than a quarter of the
  process memory limit is a memory-mapped array under `$TMPDIR` (same values).
- `epi.single.scan_peaks` (CellScan): a scATAC-native peak caller. Each window is scored by the number of
  distinct cells with a Tn5 insertion, against a depth-aware null and a Tn5-bias-corrected local background.
- `epi.single.call_peaks(adata, groupby, method=...)`: one entry point that returns a non-overlapping,
  fixed-width peak set ready for `epi.pp.make_peak_matrix`.
- `epi.tl.ot_batch`: batch correction by per-batch biwhitening of the counts and unbalanced
  entropic optimal transport to a Wasserstein barycenter; `epi.tl.batch_correct(adata, batch_key,
  method=...)` as the single entry point.

### Changed (breaking)
- **Default enhancer–gene / peak-to-gene links are now `epi.tl.link_peaks_to_genes`** (method `"e2g"`,
  `epi.tl.e2g_links`): a DEV-trained Bayesian evidence combination of a polymer-contact distance prior,
  peak-free accessibility (any interval, counted from fragments), ABC and — with RNA — metacell partial
  correlation. Output keeps the `peak_to_gene` columns plus `score` (posterior); `fdr` = 1 − `score`.
  The ArchR port `epi.tl.peak_to_gene` is unchanged (`method="peak_to_gene"`), as are
  `coaccessibility` and `contact_links`.
  - Held-out (fine-mapped eQTLs, OneK1K on 10x PBMC 10k multiome): AUPRC 0.291 vs ArchR 0.174,
    SnapATAC2 0.182, Epione `peak_to_gene` 0.156, Signac 0.152, Cicero 0.102, ABC 0.099.
  - **Not better than distance to TSS** (0.407 there; 0.506 vs 0.300 on GEUVADIS LCL eQTLs with
    GM12878 scATAC), because 73–75% of positive eQTL elements lie outside accessible chromatin; tie
    with ABC on GM12878 CRISPRi (16 positives). Report a distance baseline alongside links.
  - Speed: faster than `peak_to_gene` on the same data and threads (50k cells 16–18 s vs 18–31 s;
    100k cells 15 s vs 19 s).
- **`epi.tl.clusters` uses igraph's C Leiden by default** (`backend='igraph'`): the same objective
  as before (modularity ≡ RBConfiguration at the same resolution, weighted, iterated to convergence).
  On 50k / 100k-cell graphs the igraph partitions agree with leidenalg's as closely as leidenalg's
  own seeds do (ARI ≈ 0.6), with equal or higher modularity, and run 8-10x faster; leidenalg needs
  hours at 1M cells. The previous default is `backend='leidenalg'` (alias `'epione'`).
- `epi.pp.import_fragments(store_fragments="auto")` (new default): the in-memory fragment store is
  memory-mapped under `$TMPDIR` when it exceeds a quarter of the process memory limit (RAM or the
  cgroup / Slurm `--mem` limit). Results are identical; `True` keeps the previous behaviour.
- **Default peak caller is now CellScan** (`call_peaks(method='cellscan')`). The previous behaviour is
  `call_peaks(method='macs3')`, i.e. `epi.single.macs3` + `merge_peaks`, unchanged.
  - Held-out accuracy: on ENCODE HepG2 / MCF-7 / A549 scATAC with bulk ATAC + DNase truth, F1 of the top 50k
    peaks was 0.884 / 0.850 / 0.876 vs 0.875 / 0.837 / 0.866 for MACS3 + merge. It was also above ArchR,
    SnapATAC2, Signac, HMMRATAC and Genrich.
  - Speed: 10–30x faster (100k cells: 6 min vs 2 h 40 min, 8 threads).
  - Known weaknesses: less precise CTCF summits than Genrich / SnapATAC2 / MACS3; lower recall of peaks
    specific to a rare cluster than ArchR; peak memory 3–4x higher.
- **Default cell embedding is now BiRMT-2** (`epi.tl.birmt`, `obsm['X_birmt']`):
  `epi.tl.birmt` defaults to `version=2` (BiRMT v1 via `version=1`), and the
  `use_rep` defaults of `tl.harmony`, `tl.add_impute_weights`, `tl.peak_to_gene`,
  `tl.coaccessibility`, `tl.add_trajectory`, `tl.correlate_matrices`,
  `tl.positive_tf_regulators` and `pl.prepare_peak2gene_heatmap` change from
  `'X_iterative_lsi'` to `'X_birmt'`. Pass `use_rep='X_iterative_lsi'` to keep the
  previous behaviour; `tl.iterative_lsi` / `tl.lsi` are unchanged. Clustering stays
  `pp.neighbors` + `tl.clusters` on the embedding (BiRMT-2's own Markov-time-1
  partition is opt-in, `cluster=True`).
- **Default batch correction is now `ot_batch`** (`epi.tl.batch_correct(adata, batch_key)`,
  `obsm['X_ot_batch']`, computed from the count matrix). Harmony stays available unchanged as
  `epi.tl.harmony` / `batch_correct(method='harmony')`.
  - Held-out (SEA-AD MTG, Heart Cell Atlas v2, 10x PBMC multiome; scIB-style 0.6·bio + 0.4·batch):
    mean 0.651 vs 0.641 for the best competitor (Scanorama on the same biwhitened input), 0.622
    for BiRMT-2 + Harmony, 0.600 for iterative LSI + Harmony. The +0.010 margin is within
    run-to-run noise, so this is a tie with the best competitor: one win, one tie, one loss
    (PBMC, where LSI + Harmony is better).
  - Most of the gain comes from the biwhitened input. Per the ablations, the OT marginal coupling
    adds nothing beyond entropic soft assignment, while balanced OT is clearly worse.
  - Speed: faster than BiRMT-2 + Harmony on every evaluated set (140k cells: 139 s vs 253 s,
    8 threads); peak memory up to ~20 % higher than Harmony's pipeline on some sets.


### Performance
- `epi.tl.iterative_lsi` is matrix-free (TF-logIDF applied per row block inside the SVD products,
  bit-identical on the CPU; device blocks streamed within a budget on the GPU): +2 GiB instead of
  +22 GiB host memory at 100k cells, 1M cells within ~8 GiB of the input.
- `epi.tl.birmt` (BiRMT-2) works on the int32 sparsity pattern without value arrays or int64 index
  copies: bit-identical output with ~8 instead of ~36 bytes of extra memory per non-zero.
- `epi.tl.add_gene_score_matrix` no longer allocates a second dense output on the fragment-store
  path, and computes the `adata.X` path in row blocks.

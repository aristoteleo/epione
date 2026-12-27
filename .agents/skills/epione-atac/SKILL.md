---
name: epione-atac
description: Process Epione single-cell ATAC-seq FASTQs or fragments, assess QC and doublets, build peak matrices, or cluster and annotate accessible chromatin.
---

# Epione single-cell ATAC

- For reads, start with `single/fastq_to_fragments` and check barcode layout and reference. For fragments, use `single/preprocess`. Match chromosome sizes and GTF to the assembly before computing TSS enrichment. Preserve sample IDs when combining barcodes (`single/archr_heme_data`).
- Inspect fragment counts, TSS enrichment and nucleosome signal by sample before choosing filters. Record retained cells and doublet calls (`single/doublets`). Keep the fragment file available after reloading AnnData, since the in-memory store is process-local.
- For tiles or peaks, check the feature mask and depth association of components before building neighbors. Choose `single/iterative_lsi` or `single/atac_embedding`. Use `single/harmony` for batch correction and `single/gpu_acceleration` for device selection. Call peaks by group with `epi.single.atac.call_peaks` and rebuild counts against the common peak set.
- For interpretation choose `single/marker_heatmap`, `single/peak_anno_enrichment`, `single/module_score_groups`, `single/browser_track`, `single/trajectory` or `single/cnv`. Keep `single/impute_magic` smoothed values separate from raw counts. Report cell and feature counts plus the embedding and annotation keys.

## Adapt the example

From the Epione checkout, substitute the selected tutorial ID and bare function name below. Read the outline first, then request the relevant one-based cell range (including setup). The helper reads source only.

```sh
python scripts/epione_guide.py tutorial single/preprocess
python scripts/epione_guide.py tutorial single/preprocess 1-3
python scripts/epione_guide.py api import_fragments
```

Confirm the public import in the corresponding `__init__.py` and inspect the definition for return values and in-place changes. Replace demo paths, labels and thresholds with the user's inputs. Check optional dependencies before running selected steps. Report what ran, where outputs were saved and any skipped steps.

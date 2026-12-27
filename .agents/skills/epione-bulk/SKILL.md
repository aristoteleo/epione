---
name: epione-bulk
description: Use Epione for bulk ATAC-seq, ChIP-seq or CUT&RUN processing, BigWig tracks, differential peaks and bulk footprinting.
---

# Epione bulk assays

- Route reads by assay to `bulk/upstream_atac`, `bulk/upstream_chipseq` or `bulk/upstream_cutrun`. Run `epi.upstream.check_tools` for the selected workflow. Match paired reads, controls, aligner index and chromosome sizes before starting. Keep assay-specific filtering and peak settings.
- For tracks use `bulk/bulk_visualize` or `bulk/case_otx2_vis`. Check coordinate bounds, track normalization and shared axis scales. For `bulk/footprint` use the matching genome for bias correction and motif scanning.
- For `bulk/differential_peaks` align sample metadata to count columns or rows as required by the backend. Inspect replication, reference level and contrast direction. Use counts for count models. Report the tested peak universe, effect direction and adjusted significance. For projection onto single-cell LSI see `single/bulk_projection` and align features to the reference.

## Adapt the example

From the Epione checkout, substitute the selected tutorial ID and bare function name below. Read the outline first, then request the relevant one-based cell range (including setup). The helper reads source only.

```sh
python scripts/epione_guide.py tutorial bulk/differential_peaks
python scripts/epione_guide.py tutorial bulk/differential_peaks 1-3
python scripts/epione_guide.py api differential_peaks
```

Confirm the public import in the corresponding `__init__.py` and inspect the definition for return values and in-place changes. Replace demo paths, labels and thresholds with the user's inputs. Check optional dependencies before running selected steps. Report what ran, where outputs were saved and any skipped steps.

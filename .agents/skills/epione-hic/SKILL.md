---
name: epione-hic
description: Use Epione for single-cell or bulk Hi-C contact maps, scHiCluster or Higashi embeddings, contact decay, A/B compartments, loops and differential contacts.
---

# Epione Hi-C

Use `epi.single.hic` for cells and `epi.bulk.hic` for aggregate maps. Check assembly, bin size, chromosome naming and cell ID alignment. A collection can index files on disk with empty X.

- For per-cell cool files or scool bundles see `single/sc_hic_basics`. For barcoded pairs see `single/droplet_hic_chang2024`. For bulk maps use `bulk/hic_basics` and `bulk/hic_drosophila_zga`.
- Use raw contacts for `single/sc_hic_decay` and `single/sc_hic_compartment`. Distinguish per-cell CpG-weighted scores from projected group scores. Fit compartment_model once on pooled contacts and project each group onto those loadings. Check CpG orientation and saddle contrast.
- For `single/sc_hic_embedding`, match impute_cells and embedding backends. Use a separate output directory per resolution and parameter set to avoid reusing stale matrices.
- For `single/sc_hic_loop`, distinguish the optional calling step from the precomputed HCEA example. Calling needs scHiCluster, imputed cool files and a blacklist for shuffled FDR. Preserve group sizes and Q/E/T means and second moments for loop_anova. Merge coordinates across groups before differential_loops. Report tested and selected counts and distinguish group specificity from significance.

## Adapt the example

From the Epione checkout, substitute the selected tutorial ID and bare function name below. Read the outline first, then request the relevant one-based cell range (including setup). The helper reads source only.

```sh
python scripts/epione_guide.py tutorial single/sc_hic_loop
python scripts/epione_guide.py tutorial single/sc_hic_loop 1-3
python scripts/epione_guide.py api impute_cells
```

Confirm the public import in the corresponding `__init__.py` and inspect the definition for return values and in-place changes. Replace demo paths, labels and thresholds with the user's inputs. Check optional dependencies before running selected steps. Report what ran, where outputs were saved and any skipped steps.

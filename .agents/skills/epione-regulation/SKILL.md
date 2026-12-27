---
name: epione-regulation
description: Analyze Epione transcription factor activity, footprints, motif deviations, peak–gene links, Cicero co-accessibility and Pando or SCENIC+ regulatory networks.
---

# Epione regulatory analysis

- For motif accessibility use `single/chromvar`, `single/tf_activity` and `single/tf_regulators`. Match peak order to the motif matrix, verify background features and distinguish motif-family activity from TF expression.
- For insertion profiles choose `single/footprint` (aggregate), `single/print_footprint` (multiscale) or `single/tf_binding` (site scores). Check strand offsets and whether inserts are already shifted. Match the bias model to the assay.
- For peak pairs use `single/cicero`. Aggregate nearby cells in embedding space, align peak coordinates to chromosome lengths, then run Cicero and inspect distance and score distributions before deriving CCANs. For expression associations use `single/peak_to_gene` or `single/scenic_links` with matched cell identities and gene identifiers.
- For topic models and motif enrichment use `single/scenic_topics` and `single/scenic_cistarget`. Match ranking database genome and region coverage. For networks choose `single/scenic_egrn` or `single/pando`. Retain TF, region, gene and score provenance. Describe inferred links as associations.

## Adapt the example

From the Epione checkout, substitute the selected tutorial ID and bare function name below. Read the outline first, then request the relevant one-based cell range (including setup). The helper reads source only.

```sh
python scripts/epione_guide.py tutorial single/cicero
python scripts/epione_guide.py tutorial single/cicero 1-3
python scripts/epione_guide.py api run_cicero
```

Confirm the public import in the corresponding `__init__.py` and inspect the definition for return values and in-place changes. Replace demo paths, labels and thresholds with the user's inputs. Check optional dependencies before running selected steps. Report what ran, where outputs were saved and any skipped steps.

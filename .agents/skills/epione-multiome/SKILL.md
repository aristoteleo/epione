---
name: epione-multiome
description: Use Epione for RNA–ATAC integration, label transfer, spatial ATAC domains or cross-modality prediction and benchmarking.
---

# Epione multiome and spatial analysis

- For paired data follow `single/multimodal` and verify barcode order between modalities. For separate samples use `single/integrate` or `single/label_transfer`. Check shared features and report low-confidence or missing labels by batch.
- For `single/spatial_atac` verify spatial coordinates, units, tissue sections and cell order. `epi.tl.spatial_domains` defaults to AEGLE. Preserve an explicitly requested method and check the map for section boundaries and depth effects.
- For RNA to ATAC or reverse prediction, use `single/translate_benchmark` for comparable splits and metrics. Follow `single/translate_multidgd` for count preparation or `single/translate_scbutterfly` for chromosome blocks. Split before fitting, preserve paired identities and evaluate on held-out cells. Keep measured and predicted layers distinct. For ACESO spatial panel inference use epione-models.

## Adapt the example

From the Epione checkout, substitute the selected tutorial ID and bare function name below. Read the outline first, then request the relevant one-based cell range (including setup). The helper reads source only.

```sh
python scripts/epione_guide.py tutorial single/multimodal
python scripts/epione_guide.py tutorial single/multimodal 1-3
python scripts/epione_guide.py api spatial_domains
```

Confirm the public import in the corresponding `__init__.py` and inspect the definition for return values and in-place changes. Replace demo paths, labels and thresholds with the user's inputs. Check optional dependencies before running selected steps. Report what ran, where outputs were saved and any skipped steps.

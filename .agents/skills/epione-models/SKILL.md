---
name: epione-models
description: Use Epione sequence models and pretrained weights for ChromBPNet, seq2PRINT, gReLU variant effects, Scooby, attribution or ACESO spatial RNA to accessibility prediction.
---

# Epione models

- Start with `single/pretrained_models`. Inspect `epi.models.list_pretrained` and the chosen manifest entry before fetching weights. Check species, assembly, input window, channel order, output bins, task labels and device. Distinguish inference from training.
- Use `single/chrombpnet` for bias-aware profiles, `single/seq2print` for footprint prediction, `single/scooby_bridge` for the Scooby interface and `single/grelu_variants` for allele comparisons. Verify the reference allele against FASTA and hold sequence context fixed across alleles.
- For `single/sequence_attribution` specify the target output and baseline. Verify tensor shapes and coordinate orientation on one region before scaling. Keep attribution separate from observed effects.
- For ACESO use `single/aceso` for the mouse reference and `single/aceso_corpus` for the human corpus. Match encoder, decoder, panel gene identifiers and reference assets to the same release. Report panel overlap and distinguish predicted profiles from measured accessibility.

## Adapt the example

From the Epione checkout, substitute the selected tutorial ID and bare function name below. Read the outline first, then request the relevant one-based cell range (including setup). The helper reads source only.

```sh
python scripts/epione_guide.py tutorial single/pretrained_models
python scripts/epione_guide.py tutorial single/pretrained_models 1-3
python scripts/epione_guide.py api list_pretrained
```

Confirm the public import in the corresponding `__init__.py` and inspect the definition for return values and in-place changes. Replace demo paths, labels and thresholds with the user's inputs. Check optional dependencies before running selected steps. Report what ran, where outputs were saved and any skipped steps.

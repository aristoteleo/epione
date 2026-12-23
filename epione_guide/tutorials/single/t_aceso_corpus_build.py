"""Generate t_aceso_corpus.ipynb (ACESO v2: the corpus-scale model, ATAC and RNA heads).

Writing the notebook from a script keeps the JSON well-formed and makes the cell list reviewable in
one place. Execute afterwards with ``jupyter nbconvert --to notebook --execute --inplace``. The cells
that need the built store, the GENCODE annotation or a GPU print what is missing and carry on.
"""
import pathlib

import nbformat as nbf

CELLS = []


def md(src):
    CELLS.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src):
    CELLS.append(nbf.v4.new_code_cell(src.strip("\n")))


# ---------------------------------------------------------------------------
md(r"""
# ACESO v2 — training on a two-million-nucleus corpus

The v1 model learns one reference dataset (see the ACESO tutorial). v2 keeps the same idea — any gene
subset maps into one chromatin-state space — and trains it on a corpus instead: **2,038,905 human
nuclei**, 147 samples, 13 organs, fetal and adult, each with RNA and ATAC in the same nucleus.

Three things change, and each has a reason that was measured rather than assumed:

| Change | Why | Epione |
|---|---|---|
| the store is the contract | at 147 samples the commonest silent failure is a mis-joined row order, so one `cells.tsv` fixes the row order for every array | `epi.models.aceso.TrainingStore`, `build_training_store` |
| two views per cell, the wide one a stop-gradient teacher | a subset-only objective can only teach invariance to missing genes, never selectivity about which genes carry the state | `epi.models.aceso.train_v2_encoder` |
| a per-gene RNA head beside the 32 bp ATAC head, and named within-type axes as explicit inputs | a within-type shift of 0.73 SD arrives in a 512-dimensional `z` as a 0.0013 cosine wiggle, so it needs an axis of its own | `epi.models.aceso.train_v2_decoder`, `build_axes`, `ExonMasks` |

**Data.** The corpus is built from two public resources — a human developmental multiome atlas and
ENCODE's adult multiomes — ingested per sample and consolidated into one store. This notebook reads
the store that the paper's model was trained on; set `$ACESO_STORE` to your own.
""")

md("## Setup")

code(r"""
import json
import os
import pathlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from epione.models import aceso

aceso.paper_style()
ROOT = pathlib.Path(os.environ.get("EPIONE_ROOT", "."))
STORE = pathlib.Path(os.environ.get("ACESO_STORE", ROOT / "data/train_v2"))
print("store:", STORE, "-", "present" if (STORE / "cells.tsv").exists() else "not built here")
""")

md(r"""
## Part 0 · Stage 0, the space the states live in

Everything downstream is a map **into** one space, so the space has to be defined before anything is
trained. ACESO does not invent it: the state of a cell is its EpiAgent embedding, an ATAC foundation
model over a 1,355,445-cCRE vocabulary. RNA is later distilled *onto* something that was measured,
not onto a latent chosen for convenience.

Three steps, each a function in `epione.models.aceso`:

| step | call | what it does |
|---|---|---|
| tokenise | `tokenize_fragments` | fragments to cCRE sentences; `lift_ccre_bed` carries the vocabulary to another genome with the token ids kept |
| fine-tune | `finetune_ufe` with `UFEConfig` | EpiAgent's official unsupervised recipe (CCA + SR losses) on this corpus, with a held-out gate and early stopping |
| embed | `embed_cells` | the CLS embedding of each cell: the target `z` that stage 1 learns to predict |
""")

code(r"""
cfg0 = aceso.UFEConfig()
print({f: getattr(cfg0, f) for f in ("num_steps", "lr", "batch_size", "warmup", "alpha_for_cca",
                                     "patience", "min_gain")})
Z = pathlib.Path(os.environ.get("ACESO_Z", STORE / "z.npy"))
if Z.exists():
    z = np.load(Z, mmap_mode="r")
    print(f"state target: {z.shape[0]:,} cells x {z.shape[1]} dimensions")
else:
    print(f"no state file at {Z}; stage 0 writes it, or set $ACESO_Z")
""")

md(r"""
Stage 0 runs in its own environment (EpiAgent needs flash-attn), which is why it is a separate job
rather than a step inside the others.
""")

md(r"""
## Part 1 · The store is the contract

`build_training_store` consolidates the ingested per-sample files into one directory:

```
cells.tsv        one row per cell: cell_id, corpus, sample, organ, cell_type, stage_or_age, n_umi, n_genes
rna.h5ad         cells x scGPT-vocab genes, int32 counts, symbol-keyed
z_epiagent.npy   cells x 512, row i == cells.tsv row i
fragments/       per-sample tabix'd fragments, in real barcode space
splits.json      train / val / test BY SAMPLE, never by cell
manifest.json    sizes, md5s and the provenance of every piece
```

Two decisions inside it are worth knowing. The RNA store is **symbol-keyed** because scGPT's
vocabulary is symbols, and going back to symbols from an Ensembl index has to *sum* duplicate rows
rather than pick one; on one sample 24,540 of 38,705 genes are in the vocabulary and carry 96.9 % of
the UMIs. And the splits are **by sample**: cells from one 10x channel share ambient RNA, barcode
collisions and batch, so a cell-level split leaks all three.

```bash
python -m epione.models.aceso._store --corpus hdma,encode --all --out data/train_v2
```

`TrainingStore` reads it without touching the count matrix.
""")

code(r"""
if (STORE / "cells.tsv").exists():
    store = aceso.TrainingStore(STORE)
    print(f"{len(store.cells):,} cells x {len(store.genes):,} genes")
    print(store.summary())
    print("\nheld out:", {k: len(v) for k, v in store.splits.items()})
else:
    store = None
    print("no store here; build one with aceso.build_training_store(StoreConfig(...))")
""")

code(r"""
if store is not None:
    print(store.cells[["corpus", "sample", "organ", "cell_type", "stage_or_age", "n_umi"]].head())
    print("\ncells per organ:")
    print(store.cells.organ.value_counts().head(13).to_string())
""")

md(r"""
## Part 2 · Named within-type axes

A cell type is not one state. The axes are signed contrasts between curated marker sets, scored on
the log-normalised RNA and standardised inside the tissue where the contrast means something:

    score = mean(log1p CPM of the + markers) - mean(log1p CPM of the - markers)

They are deliberately not principal components: an axis that cannot be named cannot be checked
against biology. Tissue scope is part of the definition, so each axis ships a mask and a cell outside
its tissue gets value 0 with mask 0 — the decoder multiplies by the mask, so an undefined axis
contributes nothing rather than a confident zero.
""")

code(r"""
for name, a in aceso.AXES.items():
    print(f"{name:9s} tissue={a['tissue']}  {a['note']}")
    print(f"           + {', '.join(a['pos'][:6])} ...")
    print(f"           - {', '.join(a['neg'][:6])} ...")
""")

code(r"""
if store is not None and store.axes is not None:
    names = list(store.axes["names"])
    score, mask = store.axes["score"], store.axes["mask"]
    for i, n in enumerate(names):
        d = mask[:, i] > 0
        print(f"{n:9s} defined in {d.sum():>9,} cells ({d.mean():.1%}), "
              f"range {score[d, i].min():+.2f} .. {score[d, i].max():+.2f}")
else:
    print("no axes.npz in the store; write one with aceso.build_axes(STORE)")
""")

md(r"""
## Part 3 · Exonic masks, and why the RNA head needs no BAM

The corpus is 3'-biased UMI data. A "coverage track" built from it is a spike near the 3' end plus
library artefacts, so fitting one teaches 10x chemistry rather than regulation. The informative
quantity is per-gene expression in that cell state, which is what the count matrix already holds, so
the RNA head pools the trunk embedding over a gene's **exons** and reads out one log-rate per gene.
`ExonMasks` builds those pooling domains from GENCODE, merged across isoforms.
""")

code(r"""
masks = pathlib.Path(os.environ.get("EXON_MASKS", ROOT / "data/exon_masks/exons_hg38.npz"))
if masks.exists():
    em = aceso.ExonMasks(masks, gene_list=(store.genes if store is not None else None), bin_size=32)
    cols, M = em.window("chr14", 23_380_000, 23_380_000 + 196_608)
    print(f"{len(cols)} genes overlap the window; exonic bins per gene: "
          f"median {np.median(M.sum(1)):.0f} of {M.shape[1]}")
else:
    print(f"no masks at {masks}; build them with "
          f"aceso.build_exon_masks('gencode.v41.annotation.gff3.gz', 'data/exon_masks')")
""")

md(r"""
## Part 4 · Stage 1, two views of each cell

Each cell is read twice: an arbitrary gene subset, and a wide random view that acts as a
stop-gradient teacher.

    L = L(z_sub, z_target) + L(z_wide, z_target) + lam * L(z_sub, sg[z_wide])

Subsets are half uniform, half structured; no vendor panel is trained on, so "any gene set" stays a
testable claim and the real panels move entirely to evaluation. `max_len` 1200 and random truncation
are scGPT's own pretraining settings and are kept — scGPT's pretraining task already *is* "infer the
cell state from a random subset", which is why panel-agnostic training worked in v1 at all.
""")

code(r"""
ecfg = aceso.V2EncoderConfig(out="runs/s1_v2")
for f in ("max_len", "z_dim", "batch", "lr", "lam", "tau", "min_genes", "p_structured",
          "steps", "organ_alpha", "organ_cap"):
    print(f"{f:14s} {getattr(ecfg, f)}")
""")

md(r"""
```bash
torchrun --standalone --nproc_per_node=4 -m epione.models.aceso._v2_encoder \
    --out runs/s1_v2 --store data/train_v2
```

Organs are weighted by `organ_alpha` with a cap, because the corpus is not balanced: more than half
of it is heart, and an unweighted sampler would make the state space a heart model with annexes.
""")

md(r"""
## Part 5 · Stage 2, two heads on one trunk

The decoder reads 524,288 bp of DNA and the cell's state, and predicts

* **ATAC**: a Poisson rate per 32 bp bin, against the cell's own fragments. Bin resolution is real
  here because fragments carry exact coordinates, which is why the target is read from the tabix
  files rather than from any binned matrix;
* **RNA**: one Poisson rate per gene, pooled over that gene's exons, against the observed UMI count
  with a size-factor offset.

Both read-outs are linear in the trunk features and conditioned on `z` through a bilinear form, with
the trunk frozen by default. That is not a compromise: with a frozen trunk and a fixed `z`, FiLM,
gating, attention and hypernetworks are one bilinear operator refactored, so a linear read-out
already attains the function class — and the alternatives were trained and lost. The caveat that
travels with that argument is that it was derived for a *frozen* trunk; `freeze_trunk=False` leaves
it behind.
""")

code(r"""
dcfg = aceso.V2DecoderConfig(out="runs/s2_C")
for f in ("heads", "window", "bin", "z_dim", "cells_per_step", "lr", "w_rna", "freeze_trunk",
          "within_weight", "within_frac", "pair_frac", "axis_frac", "w_dense", "w_contrast"):
    print(f"{f:16s} {getattr(dcfg, f)}")
""")

md(r"""
```bash
torchrun --standalone --nproc_per_node=4 -m epione.models.aceso._v2_decoder \
    --out runs/s2_C --store data/train_v2 \
    --z-bank data/train_v2/zbank/z_wide.npy,data/train_v2/zbank/z_p5k.npy,\
data/train_v2/zbank/z_r2000.npy,data/train_v2/zbank/z_p480.npy \
    --axes data/train_v2/axes.npz --heads atac,rna
```

The `z-bank` is what keeps the decoder from specialising on one input width: each step draws the
cell's state from a bank of embeddings computed at different panel widths, from a wide view down to
a 480-gene panel, because a real panel carries 1–26 % of a droplet cell's UMIs.
""")

code(r"""
RUN = pathlib.Path(os.environ.get("ACESO_V2_RUN", ROOT / "aceso/runs/s2_D"))
if (RUN / "train.log").exists():
    df = aceso.read_training_log(RUN)
    fig, ax = aceso.plot_training_curve(RUN, keys=("nll", "val_spec_fetal"), show=False)
    ax[0].set_title("ACESO v2 decoder", loc="left", fontsize=13)
    print(df[[c for c in ("step", "nll", "dense", "contrast", "val_spec_fetal") if c in df]].tail(3)
          .to_string(index=False))
else:
    print(f"no run at {RUN}; set $ACESO_V2_RUN")
""")

md(r"""
## Part 6 · The conditioning input is a bank, not a vector

The decoder is conditioned on a state, and the obvious thing is to condition it on the state the
encoder produces from the full transcriptome. Measured on the full store on 2026-11-12, that is a
silent train/deploy mismatch: **a real deployment panel carries 1-26% of a cell's UMIs, and the
flagship MERFISH 480 carries 7.9%** (3.2% of its detected genes), about 12x apart in input
information from the wide view. Train on wide z and deploy on panel z and both losses stay healthy
while cell-type resolution collapses, because the decoder learns to trust a sharpness that the panel
cannot supply.

`z_bank` is the fix: a list of z files to sample among, one view drawn per step, so the decoder sees
the range of widths it will meet.

The same measurement shaped `axes`. A within-type shift that is 0.73 SD in RNA arrives at z as a
0.0013 cosine wiggle inside a 512-dimensional vector whose principal structure is cell type, and the
decoder faithfully passes on something buried: 0.3% within/across separation. A ridge probe finds the
information still present in z (r 0.347 within cardiomyocytes), so what fails is scale, not presence
— which is why the named axes are a separate, explicit input rather than something to be recovered
from z.
""")

code(r"""
print("z_bank :", dcfg.z_bank or "(single z - the configuration measurement refuted)")
print("axes   :", dcfg.axes)
for f in ("within_weight", "within_frac", "triples", "w_rna", "rna_trunk_scale"):
    if hasattr(dcfg, f):
        print(f"{f:16s} {getattr(dcfg, f)}")
""")

md(r"""
## Part 7 · Stage 3, letting the chromatin loss reach the encoder

Stages 1 and 2 optimise two different things: the encoder matches EpiAgent's embedding, the decoder
predicts chromatin from whatever the encoder gives it. Stage 3 closes the loop — the decoder's
sequence-level loss is back-propagated **into the encoder**, so the state is optimised for predicting
chromatin rather than only for matching z:

    loss = poisson_multinomial(decoder(seq, encoder(panel RNA)), single-cell targets)
           + lambda_align * [(1 - cos) + InfoNCE](encoder(panel RNA), z_EpiAgent)

The alignment term is not decoration: without it the state drifts out of the EpiAgent space and the
latent-perturbation operator stops being usable. `lambda_align` is chosen on validation. Panels are
drawn per sequence by the same `PanelSampler` as stage 1, so panel-agnosticity survives the stage.
""")

code(r"""
jcfg = aceso.JointConfig()
print({f: getattr(jcfg, f) for f in ("epochs", "lr", "cellstate_lr", "encoder_lr",
                                     "cells_per_sequence", "accum", "warmup")})
""")
md(r"""
## Part 8 · Using a trained model

A checkpoint carries the exact configuration it was trained with, so a model found on disk can say
what it is without a separate record.
""")

code(r"""
CKPT = pathlib.Path(os.environ.get("ACESO_V2_CKPT", ROOT / "aceso/runs/s2_C/final_step7937.pt"))
if CKPT.exists():
    try:
        import torch
        ck = torch.load(CKPT, map_location="cpu", weights_only=False)
        print(f"step {ck['step']}, state dimension {ck['z_dim']}, axes {list(ck.get('axes', []))}")
        print({k: ck["args"][k] for k in ("heads", "window", "bin", "cells_per_step", "freeze_trunk")})
    except ImportError:
        print("torch not installed in this environment; the checkpoint is at", CKPT)
else:
    print(f"no checkpoint at {CKPT}; set $ACESO_V2_CKPT")
""")


md(r"""
## Part 9 · A cell the corpus never saw

This is where the model is actually used, and the route depends on how the cell was measured.

**Sequenced nuclei with a gene panel.** Straight through the encoder: `predict_states` takes the
counts and returns z. This is the path the mouse embryo MERFISH of Figure 3 and the heart sections of
Figure 5 use — the latter after pooling each cell with its spatial neighbours, because the encoder was
trained at a depth those sections fall below (median 136 transcripts, 54 genes).

**Cells from another assay — an imaging panel, a whole cell, a shallow combinatorial library.** These
are *not* passed through the encoder. The encoder was trained on single-nucleus multiome RNA; another
assay has its own per-gene detection efficiency and its own compartment. Each cell is instead given
the mean z of its nearest corpus nuclei in expression space, after that efficiency has been removed
with anchor cell types. The encoder still defines the space — it produced the nuclei's states — but it
is not applied to the query cells.

Whichever route, check it rather than assume it: `knn_transfer_accuracy` asks whether the neighbours a
query cell lands among carry its own label.
""")

code(r"""
print(aceso.predict_states.__doc__.strip().splitlines()[0])
print(aceso.knn_transfer_accuracy.__doc__.strip().splitlines()[0])
print(aceso.knn_neighbors.__doc__.strip().splitlines()[0])
""")

md(r"""
One failure mode worth naming: a **whole-cell** scRNA profile encoded as if it were a nucleus lands in
the wrong place in z, because the cytoplasmic fraction changes which genes are detected. The fix is
the same per-gene calibration against a corpus group; the check is the kNN one above, and it is cheap.
""")

md(r"""
## Part 10 · A variant is the same call twice

A variant effect needs no new machinery: predict with the reference sequence and with the alternate
sequence, holding the cell state fixed, and take the difference. On the ATAC head that is a change in
accessibility at 32 bp resolution; on the RNA head it is a change in the per-gene rate, i.e. a direct
expression prediction. Because the state is an input, the same substitution can be scored in every
cell state the corpus knows — which is what Figures 4 and 6 do, across cell types, across anatomy and
across species.
""")

code(r"""
print(aceso.predict_profiles.__doc__.strip().splitlines()[0])
print(aceso.aggregate_regions.__doc__.strip().splitlines()[0])
""")

md(r"""
## Part 11 · Judging a trained model

Three questions, three functions, and they do not answer each other:

| question | function | note |
|---|---|---|
| does the predicted profile follow the measured one in a cell? | `profile_pearson` | single cells carry ~1 insertion per peak, so this is noisy by construction |
| does it follow it in a cell type? | `pseudobulk_pearson` | pooling removes that noise and asks about the type's profile |
| does it get the *differences between* types, not just the shared shape? | the centred correlation (`r_diff`) | the shared profile dominates every uncentred metric |

The third is the one that matters for a conditional model and the one that is easiest to flatter
yourself on: a model that predicts the same average profile for every cell scores well on the first
two and zero on the third.
""")

code(r"""
for f in ("profile_pearson", "pseudobulk_pearson", "knn_smoothed_pearson"):
    print(f"{f:22s} {getattr(aceso, f).__doc__.strip().splitlines()[0]}")
""")


nb = nbf.v4.new_notebook()
nb["cells"] = CELLS
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = pathlib.Path(__file__).with_name("t_aceso_corpus.ipynb")
nbf.write(nb, out)
print("wrote", out)

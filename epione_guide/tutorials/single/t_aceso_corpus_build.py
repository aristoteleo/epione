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

code(r"""
if store is not None:
    comp = (store.cells.groupby(["corpus", "organ"]).size().unstack(0).fillna(0) / 1e3)
    comp = comp.loc[comp.sum(1).sort_values().index]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    comp.plot.barh(stacked=True, ax=ax, width=0.78)
    ax.set_xlabel("nuclei (thousands)"); ax.set_ylabel("")
    ax.set_title(f"the corpus: {len(store.cells):,} nuclei", loc="left", fontsize=13)
    ax.legend(frameon=False, fontsize=9); fig.tight_layout()
else:
    print("no store here, so no composition figure; build it or set $ACESO_STORE")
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

code(r"""
if store is not None and store.axes is not None:
    names = list(store.axes["names"]); score = store.axes["score"]; mask = store.axes["mask"]
    fig, axes = plt.subplots(1, min(4, len(names)), figsize=(2.6 * min(4, len(names)), 2.5), sharey=True)
    for ax, j in zip(np.atleast_1d(axes), range(min(4, len(names)))):
        v = score[:, j][mask[:, j].astype(bool)] if mask.ndim == 2 else score[:, j]
        ax.hist(v[np.isfinite(v)], bins=60, color="#4c72b0")
        ax.set_title(names[j], fontsize=11); ax.set_xlabel("axis score")
    np.atleast_1d(axes)[0].set_ylabel("cells")
    fig.suptitle("where the cells sit on each named axis", x=0.02, ha="left", fontsize=13)
    fig.tight_layout()
else:
    print("no axes in the store; Part 2 builds them with build_axes")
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
    np.atleast_1d(ax)[0].set_title("ACESO v2 decoder", loc="left", fontsize=13)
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

code(r"""
# The panel-width measurement, recomputed here rather than quoted: for a sample of store cells, what
# share of a cell's UMIs does each real deployment panel retain?
import h5py, json as _json

PANELS = pathlib.Path(os.environ.get("ACESO_PANELS", ROOT / "data/panels/panels.tsv"))
CSR = STORE / "csr"
if PANELS.exists() and (CSR / "meta.json").exists() and (STORE / "rna.h5ad").exists():
    meta = _json.load(open(CSR / "meta.json")); n_cells, n_genes = meta["shape"]
    with h5py.File(STORE / "rna.h5ad", "r") as f:
        genes = np.array([g.decode() if isinstance(g, bytes) else g for g in f["var"]["_index"][:]])
    gi = pd.Series(np.arange(len(genes)), index=genes)
    pan = pd.read_csv(PANELS, sep="\t")
    pan = pan[pan.species.eq("human")] if "species" in pan else pan
    indptr = np.load(CSR / "indptr.npy", mmap_mode="r")
    indices = np.load(CSR / "indices.npy", mmap_mode="r")
    data = np.load(CSR / "data.npy", mmap_mode="r")
    rng = np.random.default_rng(0); rows = rng.choice(n_cells, size=1500, replace=False)
    cols, vals = [], []
    for r in rows:
        a, b = int(indptr[r]), int(indptr[r + 1])
        cols.append(np.asarray(indices[a:b])); vals.append(np.asarray(data[a:b]))
    rec = []
    for name, sub in pan.groupby("panel"):
        keep = np.zeros(n_genes, bool)
        idx = gi.reindex(sub.gene.astype(str).unique()).dropna().astype(int).to_numpy()
        keep[idx] = True
        frac = np.array([v[keep[c]].sum() / max(v.sum(), 1e-9) for c, v in zip(cols, vals)])
        rec.append({"panel": name, "n_genes": int(keep.sum()), "umi_fraction": float(np.mean(frac))})
    cov = pd.DataFrame(rec).sort_values("n_genes")
    print(cov.to_string(index=False))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(cov.n_genes, 100 * cov.umi_fraction, "o-", color="#4c72b0")
    for _, r_ in cov.iterrows():
        ax.annotate(r_.panel[:28], (r_.n_genes, 100 * r_.umi_fraction), fontsize=8,
                    xytext=(4, -3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("genes of the panel present in the store")
    ax.set_ylabel("% of a cell's UMIs retained")
    ax.set_title(f"what a deployment panel actually carries ({len(rows):,} sampled cells)",
                 loc="left", fontsize=12)
    fig.tight_layout()
else:
    missing = [str(x) for x in (PANELS, CSR / "meta.json", STORE / "rna.h5ad") if not pathlib.Path(x).exists()]
    print("cannot measure panel width here; missing:", ", ".join(missing))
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

code(r"""
Zc = pathlib.Path(os.environ.get("ACESO_Z", STORE / "z_epiagent.npy"))
if Zc.exists() and store is not None:
    z = np.load(Zc, mmap_mode="r")
    rng = np.random.default_rng(0)
    take = np.sort(rng.choice(z.shape[0], size=min(20000, z.shape[0]), replace=False))
    Zs = np.asarray(z[take], dtype=np.float32)
    lab = store.cells["cell_type"].astype(str).to_numpy()[take]
    keep = pd.Series(lab).groupby(lab).transform("size").to_numpy() >= 200
    Zs, lab = Zs[keep], lab[keep]
    good = np.isfinite(Zs).all(1)                     # a few corpus rows have no state yet
    if (~good).any():
        print(f"{int((~good).sum()):,} of {len(good):,} sampled nuclei have no finite state; dropped")
    Zs, lab = Zs[good], lab[good]
    from sklearn.decomposition import PCA
    P = PCA(n_components=2, random_state=0).fit_transform(Zs - Zs.mean(0))
    fig, ax = aceso.plot_state_embedding(P, lab)
    ax.set_title(f"the state space: {len(lab):,} corpus nuclei, PCA of z", loc="left", fontsize=12)
    print(f"{len(lab):,} nuclei, {pd.Series(lab).nunique()} cell types with >= 200 cells")
else:
    print(f"no corpus states at {Zc}; stage 0 writes them, or set $ACESO_Z")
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

code(r"""
LOCI = pathlib.Path(os.environ.get("ACESO_VARIANT_LOCI", ROOT / "paper/fig4/results/panel_c_loci"))
npz = LOCI / "ABCC6.npz"
if npz.exists():
    d = np.load(npz, allow_pickle=True)
    ref, alt = np.asarray(d["ref"]), np.asarray(d["alt"])
    states = [s.decode() if isinstance(s, bytes) else str(s) for s in np.asarray(d["states"])]
    pos, start = int(d["pos"]), int(d["start"])
    bins = np.arange(ref.shape[1]) * 32 + start
    lo = max(0, (pos - start) // 32 - 60); hi = min(ref.shape[1], (pos - start) // 32 + 60)
    fig, axes = plt.subplots(len(states), 1, figsize=(6.4, 1.05 * len(states)), sharex=True)
    for ax, k in zip(np.atleast_1d(axes), range(len(states))):
        ax.fill_between(bins[lo:hi] / 1e6, ref[k, lo:hi], color="#9aa3ad", step="mid", label="reference")
        ax.step(bins[lo:hi] / 1e6, alt[k, lo:hi], color="#d62728", lw=1.0, where="mid", label="alternate")
        ax.axvline(pos / 1e6, color="k", lw=0.6, ls=(0, (3, 3)))
        ax.set_ylabel(states[k][:16], rotation=0, ha="right", va="center", fontsize=9)
        ax.set_yticks([])
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9, loc="upper right")
    np.atleast_1d(axes)[-1].set_xlabel(f"{d['chrom']} (Mb)")
    np.atleast_1d(axes)[0].set_title("ABCC6 promoter variant: the same DNA read in each cell state",
                                     loc="left", fontsize=12)
    fig.tight_layout()
    print(f"{ref.shape[1]:,} bins of 32 bp, {len(states)} cell states, variant at {int(d['chrom']) if str(d['chrom']).isdigit() else d['chrom']}:{pos:,}")
else:
    print(f"no predicted locus at {npz}; it is written by the variant-scoring step, or set $ACESO_VARIANT_LOCI")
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

code(r"""
LFL = pathlib.Path(os.environ.get("ACESO_LIKE_FOR_LIKE",
                                  ROOT / "paper/fig5/supp_tables/TableS5_10_like_for_like.tsv"))
if LFL.exists():
    t5 = pd.read_csv(LFL, sep="\t")
    t5 = t5[t5.dna.eq("all DNA")] if "dna" in t5 else t5
    y = np.arange(len(t5))
    fig, ax = plt.subplots(figsize=(5.8, 0.42 * len(t5) + 1.2))
    ax.barh(y - 0.19, t5.measured_half_vs_half, height=0.36, color="#9aa3ad",
            label="measurement against its own other half")
    ax.barh(y + 0.19, t5.predicted_vs_half, height=0.36, color="#4c72b0",
            label="prediction against the measurement")
    ax.set_yticks(y); ax.set_yticklabels([f"{a_} · {d_}" for a_, d_ in zip(t5.axis, t5.data)], fontsize=9)
    ax.set_xlabel("Pearson r over elements"); ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("a prediction is judged against what the measurement reproduces",
                 loc="left", fontsize=12)
    fig.tight_layout()
    print(t5[["data", "axis", "elements", "measured_half_vs_half", "predicted_vs_half", "ratio"]]
          .to_string(index=False))
else:
    print(f"no like-for-like table at {LFL}; set $ACESO_LIKE_FOR_LIKE")
""")

md(r"""
## Notes

* The encoder and decoder are separate jobs on purpose: stage 1 needs scGPT, stage 2 needs the
  AlphaGenome trunk and the fragment files, and they are rarely installed in one environment.
  `aceso.require_sites(...)` resolves every external path at start-up and fails there rather than
  three hours into a job; `verify_released_weights` checks a downloaded checkpoint against its
  recorded md5 before it is loaded.
* Fragments are the ATAC target, so a sample with no fragment file contributes to stage 1 and not to
  stage 2. `TrainingStore.summary()` reports that split explicitly.
* The two heads are not on the same scale. The RNA loss reaching the shared trunk is damped by
  `rna_trunk_scale` because, measured on the shared adapters, the RNA term's gradient was 85,260x the
  ATAC term's (2.45 against 2.4e-5); left alone the ATAC head trains on what is left over. The RNA
  read-out itself always gets the full gradient.
* `freeze_trunk` defaults to True, and flipping it also invalidates the argument that a linear
  read-out suffices. It is a modelling decision, not a flag to flip idly.
* After any change of batch statistics, `recalibrate_bn` re-estimates the trunk's BatchNorm buffers;
  skipping it shifts every prediction by a constant that is easy to mistake for a result.
* The corpus is human. A model trained on it transfers to other genomes through the sequence trunk,
  but the states it knows are the ones its corpus contained — on a mouse embryo benchmark the v1
  model, trained on that organism, remains the better one.
* Every figure in this notebook is produced by the cell above it from the data it names. A cell whose
  input is absent prints what is missing and moves on, so the notebook runs anywhere Epione is
  installed; it simply has fewer figures there.
""")


nb = nbf.v4.new_notebook()
nb["cells"] = CELLS
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = pathlib.Path(__file__).with_name("t_aceso_corpus.ipynb")
nbf.write(nb, out)
print("wrote", out)

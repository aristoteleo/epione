"""Generate t_aceso.ipynb (ACESO v1: chromatin accessibility from a sparse RNA panel).

Writing the notebook from a script keeps the JSON well-formed and makes the cell list reviewable in
one place. Execute afterwards with ``jupyter nbconvert --to notebook --execute --inplace``; every
path is an environment variable with a default, and a cell whose input is absent says so and moves
on. The analysis cells use the paper's own inputs under ``$EPIONE_ROOT`` -- reference RNA, released
runs, per-window predictions and benchmark tables -- not synthetic stand-ins.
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
# ACESO — chromatin accessibility from a sparse RNA panel

A spatial transcriptomics panel measures a few hundred genes per cell and no chromatin at all.
**ACESO** reads that panel and predicts the cell's accessibility over the whole genome at 32 bp
resolution, so the same tissue section can be asked which regulatory element is open in which cell.

It is three stages, and the method is the middle one:

| Stage | What it does | Epione |
|---|---|---|
| 0 | a chromatin state space `z`: EpiAgent on the reference's own ATAC, cCREs lifted over for a non-human genome | `epi.models.aceso.lift_ccre_bed`, `finetune_ufe`, `embed_cells` |
| 1 | **the encoder**: scGPT maps *any* gene subset at *any* depth onto `z` | `epi.models.aceso.train_v1_encoder` |
| 2 | the decoder: DNA + `z` -> the cell's 32 bp profile over 524 kb | `epi.models.aceso.train_v1_decoder` |
| — | panel sampling that makes stage 1 panel-agnostic | `epi.models.aceso.PanelSpace`, `PanelSampler`, `thin_counts` |
| — | prediction, metrics, figures | `epi.models.aceso.predict_profiles`, `pseudobulk_pearson`, `plot_tracks` |

What defines ACESO is stage 1: one fixed state space that any panel maps into, so a new dataset
needs no refit. The decoder that reads `z` out is an implementation choice, and the released v1
decoder is an AlphaGenome 32 bp trunk with a linear per-cell read-out.

**Data.** The v1 model was trained on one mouse embryo multiome time course (GEO GSE205117, 43,123
cells, E7.5–E8.75) and tested on a second one that entered no fit (GSE280587). This notebook
reproduces the paper's analysis from those inputs — the reference RNA and MERFISH depth distribution
for the panel sampler, the released stage-1 and stage-2 runs, the GSE280587 per-window predictions
and the benchmark tables — rather than from synthetic stand-ins. Every path is an environment
variable with a default, and a cell whose input is absent says so and moves on.
""")

md("## Setup")

code(r"""
import os
import pathlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.sparse as sp

from epione.models import aceso

aceso.paper_style()          # 12 pt text, 13 pt titles, Arial in the SVG: the paper's typography
ROOT = pathlib.Path(os.environ.get("EPIONE_ROOT", "."))
G = ROOT / "gse205117"       # the reference multiome (GSE205117) and its released runs
FIG3 = ROOT / "paper/fig3"   # the paper's Figure 3 inputs, results and tables
print(aceso.__doc__.splitlines()[0])
""")

md(r"""
## Part 1 · Panel-agnostic sampling

The encoder is trained on gene subsets, never on one vendor panel. Every batch draws a panel size,
draws the genes, and thins the counts to the depth that platform would have delivered — a MERFISH
cell carries about 1–8 % of the UMIs of a droplet cell, so training on undiluted counts would teach
the encoder a depth it will never see.

`PanelSpace` holds what a panel can be drawn from (the genes, their variability rank, the depth
distribution to thin to); `PanelSampler` draws one; `thin_counts` does the binomial thinning.

Here the space is the paper's own: the 16,837 ortholog genes of `gse205117/rna/gex_orth_genes.tsv`,
the 480-gene MERFISH panel (`in_merfish_panel`) and the top-5,000 HVG pool (`hvg_rank`); the depth
distribution is the MERFISH E7.8–E8.75 `nCounts` of `merfish_obs.tsv.gz`.
""")

code(r"""
if (G / "rna/gex_orth_genes.tsv").exists():
    genes = pd.read_csv(G / "rna/gex_orth_genes.tsv", sep="\t")
    space = aceso.PanelSpace(
        genes=genes["mouse"].to_numpy(object),
        vocab_ids=genes["vocab_id"].to_numpy(np.int64),
        target=np.flatnonzero(genes["in_merfish_panel"].to_numpy()),   # the 480-gene MERFISH panel
        pool=np.flatnonzero(genes["hvg_rank"].to_numpy() <= 5000),     # random panels: top-5,000 HVGs
    )
    mer_obs = pd.read_csv(G / "scgpt/stage1_ft160k_mixed/merfish_obs.tsv.gz", sep="\t",
                          low_memory=False)
    depths = mer_obs.loc[mer_obs["time"] <= 8.75, "nCounts"].to_numpy(float)

    sampler = aceso.PanelSampler(space, target_depths=depths, mode="mixed")
    rng = np.random.default_rng(0)
    for _ in range(5):
        cols, scale = sampler.draw(rng)
        kind = "MERFISH panel" if len(cols) == len(space.target) else "random panel"
        print(f"{kind:14s} {len(cols):5d} genes, depth scale {scale:.2f}")
    print(f"{len(space.genes):,} ortholog genes | MERFISH panel {len(space.target)} | "
          f"HVG pool {len(space.pool):,} | MERFISH depth median {np.median(depths):.0f}")
else:
    space = None
    print(f"no reference gene table at {G / 'rna/gex_orth_genes.tsv'}; "
          f"set $EPIONE_ROOT to the paper directory")
""")

md(r"""
`thin_counts` takes the drawn depth to the cells. The panel that comes out is sparse in exactly the
way a real one is: most genes zero, a few tens of counts in total. Below: 500 real reference cells
from `gse205117/rna/gex_orth_counts.npz`, the 480-gene MERFISH panel, thinned to a depth drawn from
the MERFISH distribution.
""")

code(r"""
if space is not None and (G / "rna/gex_orth_counts.npz").exists():
    X = sp.load_npz(G / "rna/gex_orth_counts.npz").tocsr()
    X.data = X.data.astype(np.float32)                       # 43,123 reference cells x 16,837 genes
    rows = rng.choice(X.shape[0], 500, replace=False)        # 500 real reference cells
    M = X[rows][:, space.target].tocsr()                     # the 480-gene MERFISH panel
    T = aceso.thin_counts(M, rng.choice(depths, len(rows)), rng)
    print(f"MERFISH panel, {len(rows)} real cells: before {M.sum(1).mean():.0f} counts per cell, "
          f"after {T.sum(1).mean():.0f}; {(np.diff(T.indptr) == 0).mean():.0%} of cells empty")
else:
    print(f"no reference RNA at {G / 'rna/gex_orth_counts.npz'}")
""")

md(r"""
## Part 2 · Stage 1, the encoder

`V1EncoderConfig` is the released recipe: scGPT's whole-human checkpoint, distilled onto the
fine-tuned EpiAgent `z` with `(1 - cos) + symmetric InfoNCE(tau 0.07)`, Adam 1e-4, StepLR 0.9 per
epoch, and the mixed panel sampler above. `panel_mode` is the one knob that changes the claim:
`mixed` is ACESO, `fixed` trains on one panel only, `random` never shows the model the vendor panel
and so tests panel generalisation outright.
""")

code(r"""
cfg = aceso.V1EncoderConfig(out="runs/stage1_mixed", target="epiagent_z.h5ad", panel_mode="mixed")
for f in ("panel_mode", "p_merfish", "min_genes", "max_genes", "pool", "epochs", "lr", "tau", "patience"):
    print(f"{f:12s} {getattr(cfg, f)}")
""")

md(r"""
`metrics.tsv` of the released stage-1 run reports the encoder on the held-out samples for the MERFISH
panel, for random panels of 100 / 250 / 500 / 1,000 genes, and for the full transcriptome (the upper
bound of the RNA side). Those are the paper's numbers for the encoder:
""")

code(r"""
RUN1 = pathlib.Path(os.environ.get("ACESO_STAGE1_RUN", ROOT / "gse205117/scgpt/stage1_ft160k_mixed"))
if (RUN1 / "metrics.tsv").exists():
    m = pd.read_csv(RUN1 / "metrics.tsv", sep="\t")
    m["panel_set"] = m["panel"].str.replace(r"_\d+$", "", regex=True)
    g = (m.groupby("panel_set")
          .agg(n_genes=("n_genes", "max"), test_cos=("test_cos", "mean"),
               knn_cross_modal=("knn_cross_modal_acc", "mean"),
               knn_pred_space=("knn_pred_space_acc", "mean"))
          .sort_values("n_genes"))
    print(g.round(3).to_string())
else:
    print(f"no stage-1 metrics at {RUN1}; set $ACESO_STAGE1_RUN")
""")

md(r"""
Training is a GPU job of a few hours; it is a function call, or the same thing from the command
line. Splits are by sample, never by cell: cells from one channel share ambient RNA and batch, and a
cell-level split leaks all of it.

```bash
python -m epione.models.aceso._v1_encoder \
    --out runs/stage1_mixed --target epiagent_z.h5ad --panel-mode mixed
```

```python
aceso.train_v1_encoder(cfg)        # writes best.pt, z_pred_merfish_depth.npy, metrics.tsv, train.log
```
""")

md(r"""
## Part 3 · Stage 2, the decoder

The decoder sees 524,288 bp of DNA and one cell state, and predicts 6,144 bins of 32 bp. The trunk is
AlphaGenome's, frozen, with LoRA and LoCon adapters; the per-cell read-out is linear in `z`.

`V1DecoderConfig` carries the terms that were added one at a time and kept only where they paid:
`spec_weight` (a correlation loss across the cells of a sequence), `within_weight` (a contrast
between two stages of the same cell type), `cfg_drop` (classifier-free guidance), and the axis
contrast that the released checkpoint finished on.
""")

code(r"""
dcfg = aceso.V1DecoderConfig(out="runs/decoder_axes", backbone="alphagenome", decoder="scooby")
for f in ("backbone", "decoder", "spec_weight", "within_weight", "within_frac", "within_pool", "cfg_drop"):
    print(f"{f:14s} {getattr(dcfg, f)}")
""")

md(r"""
```bash
python -m epione.models.aceso._v1_decoder \
    --out runs/decoder_axes --embedding embedding.parquet \
    --backbone alphagenome --decoder scooby --within-weight 1 --within-frac 0.5
```

The run writes one JSON record per logged step to `train.log`, which is what `plot_training_curve`
reads.
""")

code(r"""
LOG = pathlib.Path(os.environ.get("ACESO_V1_RUN", ROOT / "gse205117/scooby/runs/ag_scooby_axesw_ft160k_mixed"))
if (LOG / "train.log").exists():
    df = aceso.read_training_log(LOG)
    fig, ax = aceso.plot_training_curve(LOG, keys=("loss", "val_pearson_log"), show=False)
    ax[0].set_title("ACESO v1 decoder, axis-contrast fine-tune", loc="left", fontsize=13)
    print(f"{len(df)} records, {int(df['step'].max()):,} steps; "
          f"best val Pearson(log) {df['val_pearson_log'].max():.4f}")
else:
    print(f"no run at {LOG}; set $ACESO_V1_RUN to a directory holding train.log")
""")

md(r"""
## Part 4 · What the model predicts, drawn the way the paper draws it

The point of the whole construction is that the *same DNA* gives *different* chromatin in different
cells, and that the difference is right. `plot_tracks` puts the measured and the predicted profile of
each cell type over one locus, with the called elements and the gene model underneath — the shape of
Figure 3e.

Here: the *Myh6* / *Myh7* locus on chr14 in the held-out embryo dataset, cardiomyocytes against two
cell types that should not open it.
""")

code(r"""
T7 = pathlib.Path(os.environ.get("ACESO_FIG3_TRACKS", ROOT / "paper/fig3/results/t7"))
npz = T7 / "tracks_t084.npz"
if npz.exists():
    z = np.load(npz, allow_pickle=True)
    types = list(z["types"])
    show = [t for t in ("Cardiomyocytes", "Endothelium", "Gut") if t in types]
    tracks, colors = {}, {}
    for t in show:
        j = types.index(t)
        tracks[f"{t}, measured"] = z["measured"][:, j]
        tracks[f"{t}, predicted"] = z["ag32_scooby_axesw_s4000"][:, j]
    # the element this locus was chosen for, read from the panel's own table
    meta = pd.read_csv(T7 / "panel_type_tracks.tsv", sep="\t")
    peak = meta.loc[meta.locus == "t084", "peak"].iloc[0]
    lo, hi = (int(x.replace(",", "")) for x in peak.split(":")[1].split("-"))
    regions = pd.DataFrame({"start": [lo], "end": [hi]})
    fig, axes = aceso.plot_tracks(tracks, chrom=str(z["chrom"]), start=int(z["start"]), bin_size=32,
                                  regions=regions, ylabel="insertions per bin", show=False)
    print(f"{str(z['chrom'])}:{int(z['start']):,}-{int(z['end']):,}, {len(show)} cell types")
else:
    print(f"no tracks at {npz}; set $ACESO_FIG3_TRACKS, or write your own with "
          f"aceso.predict_profiles(...) and pass the arrays to aceso.plot_tracks")
""")

md(r"""
Accessibility predicted for one cell type and measured in the same cells are two different
quantities: a rate against a Poisson-starved count. `epi.models.aceso` scores them the way the paper
does — per group with `pseudobulk_pearson`, and across cell types with the difference (centred)
correlation, which asks whether the *differences* between cell types are right rather than whether
the average profile is.

The `tracks_t084.npz` arrays are cell-type pseudobulk profiles (6,144 bins × 19 cell types), so
passing one column per cell type to `pseudobulk_pearson` gives the log1p profile correlation of
each cell type and the across-type centred correlation of the same arrays.
""")

code(r"""
if npz.exists():
    r = aceso.pseudobulk_pearson(z["ag32_scooby_axesw_s4000"], z["measured"], types, min_cells=1)
    for g_, v in r["per_group"].items():
        print(f"{str(g_):30s} r = {float(v):.3f}")
    print(f"{'mean per type':30s} r = {np.mean([float(v) for v in r['per_group'].values()]):.3f}")
    print(f"{'across types (centred)':30s} r = {r['differential']:.3f}")
else:
    print(f"no tracks at {npz}")
""")

md(r"""
## Part 5 · The Figure 3c benchmark, recomputed from the released predictions

On GSE280587 under the matched 1,000-gene panel, the benchmark scores 26 cell types over 4,476
peaks (`Table S3.1`). `PB1` is the across-peak Pearson r of pseudobulk log2(CPM + 1), `PB2_r_diff`
the Pearson r of type-minus-mean differences and `PB2_amplitude` the ratio of their standard
deviations.

The per-window expected counts (`pred_*/t*.npz`) and the observed bin counts
(`obs_gse280587.npz`) are released, so the same numbers can be recomputed here: cells with at least
50 window counts, cell types with at least 20 cells, peaks with at least 20 observed insertions
(identical to `paper/fig3/scripts/t2_metrics.py`).
""")

code(r"""
T1 = ROOT / "paper/fig3/results/t1"
T0 = ROOT / "paper/fig3/results/t0"
need = [T1 / "windows.tsv", T0 / "gse280587_peaks.bed", T1 / "obs_gse280587.npz",
        T1 / "cells_gse280587.tsv", T1 / "pred_ag32_scooby_axesw_s4000_gpu",
        T1 / "pred_scooby_rna_thinned_gpu"]
if all(p.exists() for p in need):
    W = pd.read_csv(T1 / "windows.tsv", sep="\t")
    peaks = pd.read_csv(T0 / "gse280587_peaks.bed", sep="\t", header=None,
                        names=["chrom", "start", "end"])
    cells = pd.read_csv(T1 / "cells_gse280587.tsv", sep="\t", index_col=0)

    # 32 bp bins of every window -> the peaks that fall inside it (same mapping as t2_metrics.py)
    rows = []
    for i, w in W.iterrows():
        q = peaks[(peaks.chrom == w.chrom) & (peaks.start >= w.start) & (peaks.end <= w.end)].copy()
        q["b0"] = i * 6144 + (q.start - w.start) // 32
        q["b1"] = i * 6144 + (-(-(q.end - w.start) // 32))
        rows.append(q)
    Rp = pd.concat(rows).reset_index(drop=True)
    I, J = [], []
    for j, (b0, b1) in enumerate(zip(Rp.b0, Rp.b1)):
        I += list(range(b0, b1)); J += [j] * (b1 - b0)
    B = sp.csr_matrix((np.ones(len(I), np.float32), (I, J)), shape=(len(W) * 6144, len(Rp)))
    wb = np.concatenate([np.arange(i * 6144, (i + 1) * 6144) for i in range(len(W))])
    X = sp.load_npz(T1 / "obs_gse280587.npz").tocsr()
    obs = np.asarray((X @ B).todense()).astype(np.float64)
    F = np.asarray(X[:, wb].sum(1)).ravel().astype(np.float64)

    lab_all = cells.celltype.astype(str).to_numpy()
    cm = F >= 50
    lab = lab_all[cm]
    vc = pd.Series(lab).value_counts()
    types = [t for t in vc.index if vc[t] >= 20 and t != "unassigned"]
    tm = np.isin(lab, types)
    o, Fs = obs[cm], F[cm]
    keep = o[tm].sum(0) >= 20

    def pooled_pb_metrics(pred_dir):
        Ls, Lam = [], np.zeros(len(cells))
        for wid in W.wid:
            with np.load(T1 / pred_dir / (wid + ".npz")) as d:
                Ls.append(d["R_gse280587_thinned"])
                Lam = Lam + d["T_gse280587_thinned"]
        mu = Fs[:, None] * (np.hstack(Ls)[cm] / Lam[cm, None])
        P = np.vstack([mu[tm][lab[tm] == t].sum(0) for t in types])
        Ob = np.vstack([o[tm][lab[tm] == t].sum(0) for t in types])
        Ft = np.array([Fs[tm][lab[tm] == t].sum() for t in types])
        Lp = np.log2(P / Ft[:, None] * 1e6 + 1)[:, keep]
        Lo = np.log2(Ob / Ft[:, None] * 1e6 + 1)[:, keep]
        pb1 = float(np.mean([np.corrcoef(Lp[i], Lo[i])[0, 1] for i in range(len(types))]))
        l2 = lambda Mx: np.log2(Mx / Mx.sum(1, keepdims=True) * 1e6 + 1)[:, keep]
        dp, do = l2(P), l2(Ob)
        dp, do = dp - dp.mean(0), do - do.mean(0)
        sr = lambda a, b: np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
        pb2 = float(np.nanmean([sr(dp[i], do[i]) for i in range(len(types))]))
        amp = float(np.mean([dp[i].std() / do[i].std() for i in range(len(types))]))
        return pb1, pb2, amp

    for pred_dir, name, pub in (
        ("pred_ag32_scooby_axesw_s4000_gpu", "ACESO, sparse panel", "0.7870 / 0.3935 / 0.3407"),
        ("pred_scooby_rna_thinned_gpu", "scooby, sparse panel", "0.7548 / 0.3533 / 0.0670"),
    ):
        pb1, pb2, amp = pooled_pb_metrics(pred_dir)
        print(f"{name:22s} PB1 {pb1:.4f}  PB2_r_diff {pb2:.4f}  PB2_amplitude {amp:.4f}"
              f"   [Table S3.1: {pub}]")
else:
    print("benchmark arrays not found under paper/fig3/results")
""")

md(r"""
## Part 6 · The benchmark table, the panel-size sweep and state stability

`TableS3_1_benchmark.tsv` holds the same benchmark for every method row and stratum (printed below
for all three); `plot_benchmark` draws one metric per method, shown for the pooled stratum.
`panel_size_sweep.tsv` reduces the input to random
panels of 100 / 250 / 500 / 1,000 genes (plus the 480-gene MERFISH panel) and `plot_panel_size`
draws the metric against the number of genes; the released thinned count matrices give the realised
depth of each input. `TableS3_3_state_stability.tsv` reports how well the cell state survives the
sparse input.
""")

code(r"""
S3 = ROOT / "paper/fig3/supp_tables"
if (S3 / "TableS3_1_benchmark.tsv").exists():
    bench = pd.read_csv(S3 / "TableS3_1_benchmark.tsv", sep="\t")
    q = bench[bench.metric == "PB2_r_diff"]
    print(q.pivot_table(index="row", columns="stratum", values="value").round(3).to_string())
    colors = {
        "ACESO, sparse panel": "#4a148c",
        "scooby, sparse panel": "#e0a030",
        "scooby, full transcriptome": "#8d6e63",
        "Measured ATAC, type mean": "#616161",
        "Measured ATAC, 30 nearest training nuclei": "#9e9e9e",
    }
    fig, ax = aceso.plot_benchmark(q[q.stratum == "pooled"], metric="value", method="row",
                                   colors=colors, xlabel="PB2_r_diff (across-type Pearson r)",
                                   figsize=(6.4, 3.0), show=False)
else:
    print(f"no benchmark table at {S3 / 'TableS3_1_benchmark.tsv'}")
""")

code(r"""
psf = ROOT / "paper/fig3/results/t2/panel_size_sweep.tsv"
if psf.exists():
    sweep = pd.read_csv(psf, sep="\t")
    q = sweep[sweep.metric == "PB2_r_diff"]
    fig, ax = aceso.plot_panel_size(
        q, size="genes", metric="value", method="method",
        colors={"ACESO": "#4a148c", "scooby": "#e0a030", "type mean": "#616161"},
        ylabel="PB2_r_diff", figsize=(4.6, 3.2), show=False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    print(q[q.method == "ACESO"][["genes", "value"]].round(3).to_string(index=False))
else:
    print(f"no panel-size sweep at {psf}")
""")

code(r"""
if all(p.exists() for p in need):
    for name, sub in (("100", "t0/n100/input"), ("250", "t0/n250/input"),
                      ("500", "t0/n500/input"), ("1,000", "t2/matched/input"),
                      ("MERFISH 480", "t0/nmerfish/input")):
        f = ROOT / "paper/fig3/results" / sub / "gse280587_thinned_r0_counts.npz"
        if f.exists():
            s = np.asarray(sp.load_npz(f).sum(1)).ravel()
            print(f"panel {name:12s} median {np.median(s):5.0f} counts per nucleus")
else:
    print("benchmark arrays not found under paper/fig3/results")
""")

code(r"""
stab = ROOT / "paper/fig3/supp_tables/TableS3_3_state_stability.tsv"
if stab.exists():
    print(pd.read_csv(stab, sep="\t").to_string(index=False))
else:
    print(f"no state-stability table at {stab}")
""")

md(r"""
## Notes

* Stage 0 (EpiAgent) needs its own environment because of flash-attn; stages 1 and 2 need the
  official scGPT and scooby sources and the AlphaGenome weights. `epi.models.aceso.require_sites`
  resolves all of them at start-up and fails there rather than per item, which is the difference
  between a three-second error and a wasted allocation.
* Cell-type labels in the benchmark are RNA-derived, so a classifier on the RNA panel itself scores
  above ACESO's predicted chromatin. The model transfers type identity into chromatin space; it does
  not create it.
* The decoder's within-type terms are the part that is hardest to make pay. On this reference the
  cardiomyocytes are 2 % of the cells and all from the primitive heart tube, so there is little
  within-type structure to learn; that is the data, not the architecture, and it is why v2 trains on
  a corpus (see the ACESO corpus tutorial).
* The released benchmark uses 26 cell types and 4,476 peaks (`Table S3.1`); the numbers above are
  recomputed from the per-window predictions, not copied from the table.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = CELLS
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = pathlib.Path(__file__).with_name("t_aceso.ipynb")
nbf.write(nb, out)
print("wrote", out)

"""Stage 2 — sequence decoder: scooby conditioned on the predicted chromatin state.

Built through :mod:`epione.models.scooby` (targets/dataset bit-exact with upstream scooby's
``onTheFlyMultiomeDataset``). Settings follow upstream ``scripts/train_multiome.py`` @ dbfe6cd and
the scooby paper Methods: ``Scooby.from_pretrained('johahi/borzoi-replicate-0')`` + upstream
``get_lora``; 524,288 bp input, 6,144 x 32 bp target bins, ATAC insertions x 0.05; 64 cells per
sequence, no neighbours (single-cell targets); reverse-complement and +-3 bp shift augmentation;
``poisson_multinomial_torch`` (total weight 0.2); ``add_weight_decay`` groups with lr 2e-4 and
cell-state lr 4e-4 (paper; the released config has 1e-4), weight decay 1e-6; 1,000 warm-up steps
then linear decay to 0; bf16 autocast; effective batch 8 sequences via gradient accumulation;
BatchNorm frozen and dropout off during warm-up (paper: "froze ... at the start").

Stated deviations: ATAC only (``n_tracks=1``); the shift is applied to sequence and target together
(bridge semantics; upstream shifts the sequence only); the cell embedding is ACESO's predicted z.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, asdict
from typing import Callable, Optional, Sequence

import numpy as np


@dataclass
class DecoderConfig:
    epochs: int = 40
    max_steps: int = 0
    accum: int = 8
    lr: float = 2e-4
    cellstate_lr: float = 4e-4
    weight_decay: float = 1e-6
    warmup: int = 1000
    cells_per_sequence: int = 64
    shift_aug: int = 3
    eval_every: int = 250
    workers: int = 6
    seed: int = 0
    backbone: str = "borzoi"            # or "flashzoi" (:mod:`._backbone`)


def MultiFragmentReader(readers: Sequence, names: Optional[Sequence[str]] = None):
    """Several samples' ``FragmentInsertionReader``s behind one global cell index (cells stacked in
    reader order), so cells are sampled across all samples as from upstream's merged insertion
    matrix. Returns a ``FragmentInsertionReader`` subclass instance, so ``pseudobulk`` and the
    dataset's other reader calls are inherited."""
    import scipy.sparse as sp
    from epione.models.scooby import FragmentInsertionReader

    class _Multi(FragmentInsertionReader):
        def __init__(self):            # no single fragment file: do not call the parent constructor
            self.readers = list(readers)
            self.barcodes = list(names) if names is not None else [b for r in self.readers for b in r.barcodes]

        @property
        def n_cells(self):
            return len(self.barcodes)

        def reopen(self):
            for r in self.readers:
                r.reopen()
            return self

        def window_insertions(self, chrom, start, end, *, dtype=np.float32):
            return sp.vstack([r.window_insertions(chrom, start, end, dtype=dtype) for r in self.readers]).tocsr()

    return _Multi()


def build_decoder(cell_emb_dim: int, device: str = "cuda", checkpoint: Optional[str] = None, train: bool = True,
                  backbone: str = "borzoi", conditioning: str = "linear", conditioning_config=None):
    """scooby with upstream LoRA, ATAC track only, on Borzoi or Flashzoi (:mod:`._backbone`; on Flashzoi
    the attention LoRA is added on the q/v rows of the fused Wqkv). ``checkpoint`` overrides the
    backbone's default weights.

    ``conditioning`` chooses where the cell state enters the decoder:

    ``"linear"`` (default)
        the published model: the trunk is cell-independent and z sets the weights of the 1x1 read-out.
    ``"molora"``
        a mixture of LoRA experts in the upper trunk, so the state changes the sequence features
        themselves (:mod:`._molora`); ``conditioning_config`` takes a :class:`._molora.MoLoRAConfig`.
    ``"film"``
        FiLM modulation of the trunk features (:mod:`._filmhead`); ``conditioning_config`` takes a
        :class:`._filmhead.FiLMConfig`.

    The two state-conditioned variants are kept as supported alternatives, not as the default: on the
    held-out benchmark they did not beat the linear read-out, and the MoLoRA gate collapsed to a per-cell
    entropy of 1.351 against a possible ln 4 = 1.386, which makes the mixture one unconditional adapter.
    Both are available for retraining on a different corpus, where the gate may behave differently.
    """
    if conditioning not in ("linear", "molora", "film"):
        raise ValueError(f"conditioning must be 'linear', 'molora' or 'film', got {conditioning!r}")
    if conditioning == "molora":
        from ._molora import MoLoRAConfig, build_aceso_decoder
        return build_aceso_decoder(cell_emb_dim, config=conditioning_config or MoLoRAConfig(), device=device,
                                   checkpoint=checkpoint, train=train, backbone=backbone)
    if conditioning == "film":
        from ._filmhead import FiLMConfig, build_film_decoder
        return build_film_decoder(cell_emb_dim, config=conditioning_config or FiLMConfig(), device=device,
                                  checkpoint=checkpoint, train=train, backbone=backbone)
    if backbone == "alphagenome":
        from ._alphagenome import load_alphagenome_scooby
        return load_alphagenome_scooby(cell_emb_dim, device=device, train=train, weights=checkpoint)
    from epione.models import scooby as sb
    from ._backbone import BACKBONES, add_attention_lora
    model = sb.load_scooby(checkpoint or BACKBONES[backbone], cell_emb_dim=cell_emb_dim, n_tracks=1, lora=True,
                           train=train, device=device, disable_cache=True, use_transform_borzoi_emb=False)
    add_attention_lora(model, train=train)
    return model


def set_stabilise(model, on: bool):
    """BatchNorm in eval mode and dropout off (on=True), otherwise normal training mode."""
    import torch.nn as nn
    model.train()
    if on:
        for m in model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm, nn.Dropout)):
                m.eval()


def _bn_buffer_names(model) -> set:
    import torch.nn as nn
    return {f"{mn}.{bn}" if mn else bn for mn, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)
            for bn, _ in m.named_buffers(recurse=False)}


def trainable_state(model) -> dict:
    """every trained parameter (LoRA / Locon adapters incl. MoLoRA experts, cell-state hypernetworks / gate, FiLM head)
    and the BatchNorm running statistics: upstream freezes BN only during warm-up, so Borzoi's / Flashzoi's BN
    statistics change during training and the model is wrong without them (2026-10-15: a checkpoint without them
    scored val r 0.004 instead of 0.16; AlphaGenome's RMSBatchNorm never updates its statistics); and the MoLoRA
    gate bias (``balance="bias"``)."""
    keep = {n for n, p in model.named_parameters() if p.requires_grad} | _bn_buffer_names(model)
    keep |= {n for n, _ in model.named_buffers() if n.endswith("gate_bias")}          # MoLoRA balance="bias"
    # the whole gate, parameters and buffers: with an EMA codebook (gate_mode="vq") the codes are not trained by
    # the optimizer and the EMA statistics are buffers, so neither would be caught by the requires_grad filter
    keep |= {n for n, _ in model.named_parameters() if "cell_state_to_gate" in n}
    keep |= {n for n, _ in model.named_buffers() if "cell_state_to_gate" in n}
    return {k: v for k, v in model.state_dict().items() if k in keep}


def recalibrate_bn(model, sequences, device="cuda") -> int:
    """Re-estimate BatchNorm running statistics (cumulative average) from one-hot training sequences [L, 4], for
    checkpoints saved without them (before 2026-10-15). Only the BN layers are in training mode; no gradients.
    Returns the number of sequences used. ``model`` needs ``forward_seq_to_emb``."""
    import torch
    import torch.nn as nn
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    mom = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats(); m.momentum = None
    model.eval()
    for m in bns:
        m.train()
    n = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
        for x in sequences:
            model.forward_seq_to_emb(torch.as_tensor(x)[None].permute(0, 2, 1).to(device)); n += 1
    for m, mo in zip(bns, mom):
        m.momentum = mo
    model.eval()
    return n


def param_groups(model, lr: float, cellstate_lr: float, weight_decay: float):
    """upstream ``add_weight_decay`` groups; the ACESO decoder adds its gate to the cell-state group"""
    if hasattr(model, "param_groups"):
        return model.param_groups(lr, cellstate_lr, weight_decay)
    from scooby.utils.utils import add_weight_decay
    return add_weight_decay(model, lr=lr, cellstate_lr=cellstate_lr, weight_decay=weight_decay)


def aux_loss(model):
    """the ACESO decoder's expert load-balancing term (0 for plain scooby)"""
    return model.balance_loss() if hasattr(model, "balance_loss") else 0.0


def profile_pearson(model, loader, device: str = "cuda", embed: Optional[Callable] = None):
    """Validation as upstream: Pearson of log1p(pred) vs log1p(target), pooled and per cell.
    ``embed(ce)`` maps the dataset's per-cell payload to states (identity by default)."""
    import torch
    from scipy import stats
    model.eval(); P, T = [], []
    with torch.no_grad():
        for x, rc, y, ce in loader:
            e = ce.to(device) if embed is None else embed(ce)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x.permute(0, 2, 1).to(device), e).float()
            P.append(out.squeeze(0).cpu().numpy()); T.append(y.squeeze(0).numpy())
    P, T = np.concatenate(P), np.concatenate(T)
    r_all = stats.pearsonr(np.log1p(P).ravel(), np.log1p(T).ravel())[0]
    r_cell = np.nanmean([stats.pearsonr(np.log1p(P[:, j]), np.log1p(T[:, j]))[0] for j in range(P.shape[1])])
    return float(r_all), float(r_cell)


def make_optimizer(model, params_groups, c, total: int):
    import torch
    opt = torch.optim.AdamW(params_groups)
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=1e-7, total_iters=c.warmup),
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.0, total_iters=max(total - c.warmup, 1))],
        milestones=[c.warmup])
    return opt, sched


def train_decoder(model, train_ds, val_ds, out_dir: str, config: DecoderConfig = DecoderConfig(), resume: bool = True,
                  device: str = "cuda", log: Callable = print):
    """Train scooby on ``ScoobyATACDataset``s (``embedding`` = predicted z). Writes ``last.pt``,
    ``best.pt`` (trainable weights + optimiser state) and ``train.log``; resumable."""
    import torch
    from epione.models import scooby as sb
    from scooby.utils.utils import poisson_multinomial_torch
    c = config
    os.makedirs(out_dir, exist_ok=True); torch.manual_seed(c.seed)
    dl = torch.utils.data.DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=c.workers,
                                     worker_init_fn=sb.worker_init, persistent_workers=True, prefetch_factor=4)
    vdl = torch.utils.data.DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2, worker_init_fn=sb.worker_init)
    total = c.max_steps or c.epochs * math.ceil(len(train_ds) / c.accum)
    opt, sched = make_optimizer(model, param_groups(model, c.lr, c.cellstate_lr, c.weight_decay), c, total)
    step, best = 0, -1.0
    ck = os.path.join(out_dir, "last.pt")
    if resume and os.path.exists(ck):
        s = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(s["model"], strict=False); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        step, best = s["step"], s["best"]; log(f"resumed at step {step}")
    flog = open(os.path.join(out_dir, "train.log"), "a"); t0 = time.time()
    while step < total:
        for k, (x, rc, y, ce) in enumerate(dl):
            set_stabilise(model, step < c.warmup)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x.permute(0, 2, 1).to(device, non_blocking=True), ce.to(device))
            loss = (poisson_multinomial_torch(out.float(), y.to(device).float(), total_weight=0.2) + aux_loss(model)) / c.accum
            loss.backward()
            if (k + 1) % c.accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 20 == 0:
                rec = dict(step=step, loss=round(loss.item() * c.accum, 6), lr=sched.get_last_lr()[0],
                           s_per_step=round((time.time() - t0) / 20, 2))
                log(json.dumps(rec)); flog.write(json.dumps(rec) + "\n"); flog.flush(); t0 = time.time()
            if step % c.eval_every == 0 or step == total:
                r_all, r_cell = profile_pearson(model, vdl, device)
                rec = dict(step=step, val_pearson_log=r_all, val_pearson_per_cell=r_cell)
                log(json.dumps(rec)); flog.write(json.dumps(rec) + "\n"); flog.flush()
                state = {"model": trainable_state(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "step": step, "best": max(best, r_all), "config": asdict(c)}
                torch.save(state, ck)
                if r_all > best:
                    best = r_all; torch.save(state, os.path.join(out_dir, "best.pt"))
            if step >= total:
                break
    return model

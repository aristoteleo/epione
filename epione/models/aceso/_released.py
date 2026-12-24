"""The ACESO release on Zenodo: where the checkpoints are, that they are intact, and how to load them.

The model archive (``epione_paper_aceso_models.tar``) unpacks to ``weights/`` beside ``MODELS.tsv``,
one row per file: the file under ``weights/``, its original path in the project tree, its size, its
sha256, the model and component it belongs to, what it was derived from, and the figures it stands
behind. The archive is the only copy of the checkpoints the paper's figures were drawn from, so the
first thing a tutorial that quotes the paper's numbers should do is say where the archive is and
that its bytes are the ones the paper used.

Nothing here downloads. The archive is unpacked and pointed at with ``$ACESO_WEIGHTS`` (or it sits
beside the project tree as ``../models/weights``, which is how the Zenodo archive is laid out:
``project/`` and ``models/`` are siblings).

Checkpoint flavours
-------------------
``aceso_mouse/rna_encoder_stage1_ft160k_mixed.best.pt``
    the v1 (mouse embryo) RNA encoder: scGPT's ``TransformerModel`` state dict plus the linear head
    that projects to the EpiAgent chromatin state. Built by :func:`load_released_encoder`.
``aceso_mouse/decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt``
    the v1 decoder's trainable parts — the LoRA/LoCon adapters on the frozen AlphaGenome trunk, the
    cell-state MLP and the read-out. It carries no trunk weights: build the trunk with
    ``epione.models.aceso._decoder.build_decoder`` (which needs the AlphaGenome weights) and load the
    adapters with :func:`load_released_decoder`.
``aceso_human/*`` and ``fig5_cohort/*``
    v2 decoder checkpoints (``args`` / ``z_dim`` / ``axes`` rather than ``molora``); read them with
    :func:`released_checkpoint`, they are built by ``epione.models.aceso._v2_decoder``.
``fig5_cohort/*.npz``, ``fig6/mouse_state_head_W.npz``
    small linear heads on frozen ACESO features: plain ``numpy.load``.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional, Sequence

# ACESO-mouse files the v1 tutorial loads (Figure 3, S5, S6)
MOUSE_ENCODER = "aceso_mouse/rna_encoder_stage1_ft160k_mixed.best.pt"
MOUSE_DECODER = "aceso_mouse/decoder_ag_scooby_axesw_ft160k_mixed.step4000.pt"
MOUSE_DECODER_INIT = "aceso_mouse/decoder_ag_scooby_ft160k_mixed.best.pt"
MOUSE_STATES = "aceso_mouse/epiagent_mouse_target_states_ft_step160k.h5ad"


def _candidates(path=None) -> list:
    out = []
    if path:
        out.append(Path(path))
    if os.environ.get("ACESO_WEIGHTS"):
        out.append(Path(os.environ["ACESO_WEIGHTS"]))
    root = os.environ.get("EPIONE_ROOT") or os.getcwd()
    out += [Path(root) / "zenodo/models",            # the project tree this repository was built in
            Path(root).parent / "models",             # the Zenodo layout: project/ and models/ siblings
            Path(root) / "models/weights", Path(root) / "models"]
    return out


def released_weights_dir(path=None, required: bool = True) -> Optional[Path]:
    """Resolve the unpacked Zenodo model archive: ``weights/`` + ``MODELS.tsv``.

    In order: the argument, ``$ACESO_WEIGHTS``, ``$EPIONE_ROOT/zenodo/models``, ``$EPIONE_ROOT/../models``, ``$EPIONE_ROOT/models`` (the
    folder holding ``MODELS.tsv`` and ``weights/``). Raises ``FileNotFoundError``
    listing what was tried when ``required`` and nothing exists.
    """
    for c in _candidates(path):
        if (Path(c) / "MODELS.tsv").exists():
            return Path(c)
    if required:
        raise FileNotFoundError(
            "ACESO weights not found. Unpack epione_paper_aceso_models.tar and point $ACESO_WEIGHTS "
            "at the folder holding weights/ and MODELS.tsv. Tried: "
            + ", ".join(str(c) for c in _candidates(path)))
    return None


def released_table(path=None) -> "object":
    """``MODELS.tsv`` as a DataFrame, plus an ``exists`` column (whether the file is on disk)."""
    import pandas as pd

    w = released_weights_dir(path)
    df = pd.read_csv(w / "MODELS.tsv", sep="\t")
    df["exists"] = [(w / "weights" / f).exists() for f in df["file"]]
    return df


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_released_weights(path=None, sha: bool = True, files: Optional[Sequence[str]] = None):
    """Check the files against ``MODELS.tsv``: size always, sha256 when ``sha``.

    Returns the table with ``bytes_ok`` / ``sha_ok`` columns (``sha_ok`` is ``None`` where not
    checked). ``files`` restricts the check to those entries, e.g. the two files of the mouse encoder.
    """
    df = released_table(path)
    if files is not None:
        df = df[df["file"].isin(list(files))].reset_index(drop=True)
    w = released_weights_dir(path)
    bytes_ok, sha_ok = [], []
    for f, b, h in zip(df["file"], df["bytes"], df["sha256"]):
        p = w / "weights" / f
        ok = p.exists() and p.stat().st_size == int(b)
        bytes_ok.append(bool(ok))
        sha_ok.append(bool(ok and _sha256(p) == h) if sha else None)
    out = df.copy()
    out["bytes_ok"] = bytes_ok
    out["sha_ok"] = sha_ok
    return out


def released_checkpoint(name: str, path=None):
    """``torch.load`` one file of the release by its ``MODELS.tsv`` name (or an absolute path)."""
    import torch

    p = Path(name)
    if not p.is_absolute():
        p = released_weights_dir(path) / "weights" / name
    if not p.exists():
        raise FileNotFoundError(f"no ACESO checkpoint at {p}")
    return torch.load(p, map_location="cpu", weights_only=False)


def load_released_decoder(name: str = MOUSE_DECODER, path=None, device: str = "cpu",
                          alphagenome_weights: Optional[str] = None):
    """The v1 decoder: AlphaGenome 32 bp trunk (frozen) + the released adapters and read-out.

    The checkpoint stores the trainable tensors only (LoRA/LoCon adapters, the cell-state MLP, the
    read-out) and the config it was trained with (``ck["molora"]``). This builds the trunk with
    :func:`epione.models.aceso._decoder.build_decoder` and loads the adapters on top, refusing to
    return a model when any adapter tensor is missing. The AlphaGenome weights themselves are not in
    the release: ``$ACESO_AG_WEIGHTS`` or ``$EPIONE_ROOT/external/alphagenome/model_all_folds.safetensors``.
    """
    import torch

    from ._decoder import build_decoder
    from ._sites import site_path

    ck = released_checkpoint(name, path=path)
    cfg = ck.get("molora") or {}
    if "emb_dim" not in ck:
        raise ValueError(f"{name} is not a v1 decoder checkpoint (no emb_dim); it belongs to the v2 "
                         f"trainings (see epione.models.aceso._v2_decoder)")
    backbone = cfg.get("backbone", "alphagenome")
    w = alphagenome_weights
    if w is None and backbone == "alphagenome":
        w = site_path("alphagenome_weights", required=False)
    model = build_decoder(int(ck["emb_dim"]), device=device, backbone=backbone, checkpoint=w, train=False)
    state = model.state_dict()
    res = model.load_state_dict(ck["model"], strict=False)
    adapter = {k for k in state if ("lora" in k or "locon" in k or k.startswith("cell_state_to_conv"))}
    missing = sorted(adapter - set(ck["model"]))
    if res.unexpected_keys or missing:
        raise ValueError(f"{name} does not fit this model: unexpected {res.unexpected_keys[:3]}, "
                         f"{len(missing)} adapter tensors missing ({missing[:3]})")
    model.eval()
    model.step = int(ck.get("step", -1))
    model.best = float(ck.get("best", float("nan")))
    model.decoder_config = cfg
    return model


def load_released_encoder(name: str = MOUSE_ENCODER, path=None, device: str = "cpu"):
    """The v1 RNA encoder: scGPT's ``TransformerModel`` (whole-human checkpoint, fine-tuned) + head.

    Needs the official scGPT source (``$SCGPT_SRC``) and the scGPT checkpoint directory with
    ``vocab.json`` / ``args.json`` (``$SCGPT_MODEL_DIR``) — both resolved by
    :func:`epione.models.aceso.site_path`. Returns ``(model, head, vocab)``:

        h = model._encode(gene_ids, expressions, src_key_padding_mask=gene_ids.eq(pad))
        z = F.normalize(head(h)[:, 0, :].float(), dim=1)          # (cells, 512), unit norm
    """
    import json
    import sys

    import torch
    import torch.nn as nn

    from ._sites import site_path

    sys.path.insert(0, site_path("scgpt_src"))
    from scgpt.model import TransformerModel
    from scgpt.tokenizer import GeneVocab

    md = site_path("scgpt_model")
    vocab = GeneVocab.from_file(f"{md}/vocab.json")
    for s in ("<pad>", "<cls>", "<eoc>"):
        if s not in vocab:
            vocab.append_token(s)
    cfg = json.load(open(f"{md}/args.json"))
    ck = released_checkpoint(name, path=path)
    head = nn.Linear(cfg["embsize"], int(ck["head"]["weight"].shape[0]))
    model = TransformerModel(ntoken=len(vocab), d_model=cfg["embsize"], nhead=cfg["nheads"],
                             d_hid=cfg["d_hid"], nlayers=cfg["nlayers"], nlayers_cls=cfg["n_layers_cls"],
                             n_cls=1, vocab=vocab, dropout=cfg["dropout"], pad_token=cfg["pad_token"],
                             pad_value=cfg["pad_value"], do_mvc=True, do_dab=False,
                             use_batch_labels=False, domain_spec_batchnorm=False,
                             explicit_zero_prob=False, use_fast_transformer=False, pre_norm=False)
    model.load_state_dict(ck["model"])
    head.load_state_dict(ck["head"])
    model.to(device).eval()
    head.to(device).eval()
    model.encoder_args = ck.get("args", {})
    return model, head, vocab

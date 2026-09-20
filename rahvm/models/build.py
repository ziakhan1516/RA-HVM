"""Build RA-HVM and its stages from a config dict."""
import os

import torch
import yaml

from .ho_vmamba import HOVMamba
from .loading import load_backbone
from .rahvm import RAHVM
from .region_branch import RegionalBranch
from .stage1_ar import HOVMambaAR

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SIZES = {"base": dict(embed_dim=768, depth=12), "large": dict(embed_dim=1024, depth=24),
         "tiny": dict(embed_dim=192, depth=4)}


def load_config(path, overrides=None):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for k, v in (overrides or {}).items():
        if v is None:
            continue
        node, *rest = k.split(".")
        if rest:
            cfg.setdefault(node, {})
            cfg[node][".".join(rest)] = v
        else:
            cfg[k] = v
    return cfg


def _abs(p):
    if not p:
        return p
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def build_backbone(cfg):
    m = cfg.get("model", cfg)
    size = m.get("size", "base")
    bb = HOVMamba(img_size=m.get("image_size", 224), patch_size=m.get("patch_size", 16),
                  patch_order=m.get("patch_order", "hilbert"),
                  d_state=m.get("d_state", 16),
                  drop_path_rate=m.get("drop_path_rate", 0.0),
                  scan_backend=m.get("scan_backend", "auto"),
                  grad_checkpointing=m.get("grad_checkpointing", False),
                  **SIZES[size])
    ckpt = _abs(m.get("backbone_ckpt"))
    if ckpt and os.path.isfile(ckpt):
        load_backbone(bb, ckpt)
    elif ckpt:
        print(f"[backbone] WARNING: {ckpt} not found; using random init")
    return bb


def build_stage1(cfg):
    m = cfg.get("model", cfg)
    return HOVMambaAR(build_backbone(cfg), target=m.get("ar_target", "pixel"),
                      mask_ratio=m.get("mask_ratio", 0.15))


def build_rahvm(cfg, stage="generation"):
    m = cfg.get("model", cfg)
    bb = build_backbone(cfg)
    regional = None
    if m.get("use_regional", True):
        regional = RegionalBranch(num_proposals=m.get("num_proposals", 50),
                                  num_heads=m.get("region_heads", 8),
                                  detector_ckpt=_abs(m.get("detector_ckpt")),
                                  region_source=m.get("region_source", "detector"),
                                  unnormalize_input=m.get("detector_unnormalize", False),
                                  freeze=True)
        if not m.get("use_region_enhancement", True):
            import torch.nn as nn
            D = regional.D
            regional.enhance = nn.Sequential(                 # ablation: plain RoI features
                nn.LayerNorm(D), nn.Linear(D, 2 * D))
            regional.out_dim = 2 * D

    nq = m.get("num_query_token", 64 if stage == "generation" else 16)
    model = RAHVM(bb, regional, num_query_token=nq,
                  fusion_width=m.get("fusion_width", 512),
                  embed_dim=m.get("embed_dim", 256),
                  bert_dir=_abs(m.get("bert_dir")),
                  clinicalbert_dir=_abs(m.get("clinicalbert_dir")),
                  gpt2_dir=_abs(m.get("gpt2_dir")),
                  max_txt_len=m.get("max_txt_len", 100),
                  freeze_backbone=m.get("freeze_backbone", True),
                  freeze_gpt2_body=m.get("freeze_gpt2_body", True),
                  use_regional=m.get("use_regional", True),
                  use_qformer=m.get("use_qformer", True))
    ckpt = _abs(m.get("resume"))
    if ckpt and os.path.isfile(ckpt):
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = blob.get("model", blob)
        trainable_only = bool(blob.get("trainable_only")) if isinstance(blob, dict) else False
        sd = _adapt_query_tokens(sd, model)
        info = model.load_state_dict(sd, strict=False)
        if trainable_only:
            # A trainable-only checkpoint deliberately omits the frozen modules, which are
            # already loaded from the pretrained dirs -- "missing" here is expected, not a fault.
            print(f"[rahvm] resumed {os.path.basename(ckpt)}: restored {len(sd)} trainable "
                  f"tensors; {len(info.missing_keys)} frozen tensors kept from pretrained "
                  f"weights; unexpected={len(info.unexpected_keys)}")
        else:
            print(f"[rahvm] resumed {os.path.basename(ckpt)}: "
                  f"missing={len(info.missing_keys)} unexpected={len(info.unexpected_keys)}")
        if info.unexpected_keys:
            print(f"  WARNING unexpected keys: {info.unexpected_keys[:5]}")
    return model


def _adapt_query_tokens(sd, model):
    """Representation learning uses 16 queries, generation 64 (Sec. 3.2). Interpolate
    rather than dropping the learned queries when the count changes."""
    k = "qformer.query_tokens"
    if k in sd and model.qformer is not None:
        old, new = sd[k], model.qformer.query_tokens
        if old.shape != new.shape:
            src = old.transpose(1, 2)                          # (1, hidden, n_old)
            out = torch.nn.functional.interpolate(src, size=new.shape[1], mode="linear",
                                                  align_corners=False)
            sd[k] = out.transpose(1, 2)
            print(f"[rahvm] query tokens {old.shape[1]} -> {new.shape[1]} (interpolated)")
    return sd


def save_config(cfg, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

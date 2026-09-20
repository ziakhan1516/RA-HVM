"""Checkpoint loading helpers for the HO-VMamba backbone."""
import os

import torch


def _strip(sd):
    """Unwrap common checkpoint containers and strip DDP prefixes."""
    for k in ("model", "state_dict", "module"):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
    return {k.replace("module.", "", 1): v for k, v in sd.items()}


def load_arm_checkpoint(model, ckpt_path, verbose=True):
    """Initialize HOVMamba from an ARM pretrained checkpoint (ARM-PT-B/L.pth).

    ARM pretrains at 192px (12x12 = 144 patches) while RA-HVM runs at 224px (14x14 = 196).
    pos_embed is a *fixed* 2D sin-cos table, so it is regenerated for the target grid rather
    than interpolated, and deliberately skipped here. ARM's AR-decoder head (ar_*, dec_*,
    enc2dec, norm_1..4) has no counterpart in the encoder and is dropped.
    """
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(ckpt_path)
    sd = _strip(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    tgt = model.state_dict()

    keep, skipped_shape, dropped = {}, [], []
    for k, v in sd.items():
        if k == "pos_embed":
            dropped.append(k)          # regenerated for the 14x14 grid
            continue
        if k not in tgt:
            dropped.append(k)          # ARM AR-decoder head
            continue
        if tuple(tgt[k].shape) != tuple(v.shape):
            skipped_shape.append((k, tuple(v.shape), tuple(tgt[k].shape)))
            continue
        keep[k] = v

    missing = [k for k in tgt if k not in keep and k != "pos_embed"]
    model.load_state_dict(keep, strict=False)
    if verbose:
        print(f"[ARM init] loaded {len(keep)}/{len(tgt)} tensors from {os.path.basename(ckpt_path)}")
        if skipped_shape:
            print(f"  shape-mismatch skipped ({len(skipped_shape)}): {skipped_shape[:5]}")
        if missing:
            print(f"  left at init ({len(missing)}): {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        head = [k for k in dropped if k != "pos_embed"]
        print(f"  dropped ARM AR-head tensors: {len(head)} (+ pos_embed, regenerated)")
    return {"loaded": len(keep), "missing": missing, "skipped": skipped_shape}


def load_backbone(model, ckpt_path, verbose=True):
    """Load either an ARM checkpoint or an RA-HVM stage-1 checkpoint into HOVMamba."""
    sd = _strip(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    if any(k.startswith("backbone.") for k in sd):          # RA-HVM stage-1 save
        sd = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
        info = model.load_state_dict(sd, strict=False)
        if verbose:
            print(f"[stage1 init] loaded from {os.path.basename(ckpt_path)}; "
                  f"missing={len(info.missing_keys)} unexpected={len(info.unexpected_keys)}")
        return info
    return load_arm_checkpoint(model, ckpt_path, verbose=verbose)

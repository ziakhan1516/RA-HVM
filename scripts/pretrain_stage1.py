"""Stage 1: autoregressive pre-training of HO-VMamba (paper Sec. 2.1.1).

    python scripts/pretrain_stage1.py --config configs/iu_xray_small.yaml
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.engine.trainer import make_loaders, train_stage1     # noqa: E402
from rahvm.models.build import build_stage1, load_config, save_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--ar-target", choices=["pixel", "token"])
    ap.add_argument("--patch-order", choices=["hilbert", "raster", "zorder", "random"])
    ap.add_argument("--limit", type=int, help="cap dataset size (debugging)")
    ap.add_argument("--out-dir", help="override stage1.out_dir")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg = load_config(a.config)
    s1 = cfg["stage1"]
    for k, v in [("epochs", a.epochs), ("batch_size", a.batch_size), ("lr", a.lr)]:
        if v is not None:
            s1[k] = v
    if a.ar_target:
        cfg["model"]["ar_target"] = a.ar_target
    if a.patch_order:
        cfg["model"]["patch_order"] = a.patch_order
    if a.limit:
        cfg["data"]["limit"] = a.limit
    if a.out_dir:
        s1["out_dir"] = a.out_dir

    device = torch.device(a.device)
    torch.manual_seed(cfg.get("seed", 42))

    model = build_stage1(cfg).to(device)
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[stage1] HO-VMamba-{cfg['model'].get('size','base')} "
          f"order={cfg['model'].get('patch_order','hilbert')} "
          f"target={cfg['model'].get('ar_target','pixel')} trainable={n / 1e6:.1f}M")

    loaders = make_loaders(cfg["data"], s1["batch_size"], splits=("train", "val"))
    save_config(cfg, os.path.join(s1["out_dir"], "config.yaml"))
    best = train_stage1(model, loaders, s1, device)
    print(f"[stage1] best val loss {best:.4f} -> {s1['out_dir']}/stage1_best.pth")


if __name__ == "__main__":
    main()

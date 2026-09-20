"""Training / evaluation loops for the three RA-HVM stages."""
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader

from ..data.datasets import build_dataset, collate
from ..utils.metrics import compute_all


# ---------------------------------------------------------------------------- schedule
def cosine_lr(optimizer, base_lr, step, total_steps, warmup_steps, min_lr=0.0):
    if step < warmup_steps:
        lr = base_lr * (step + 1) / max(warmup_steps, 1)
    else:
        p = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * min(p, 1.0)))
    for g in optimizer.param_groups:
        g["lr"] = lr
    return lr


def make_loaders(data_cfg, batch_size, num_workers=0, splits=("train", "val", "test")):
    out = {}
    for sp in splits:
        ds = build_dataset(data_cfg, sp)
        out[sp] = DataLoader(ds, batch_size=batch_size, shuffle=(sp == "train"),
                             num_workers=num_workers, collate_fn=collate,
                             drop_last=(sp == "train" and len(ds) > batch_size),
                             pin_memory=torch.cuda.is_available())
    return out


class AvgMeter(dict):
    def add(self, d):
        for k, v in d.items():
            v = float(v)
            if k not in self:
                self[k] = [0.0, 0]
            self[k][0] += v
            self[k][1] += 1

    def mean(self):
        return {k: s / n for k, (s, n) in self.items() if n}


# ---------------------------------------------------------------------------- stage 1
def train_stage1(model, loaders, cfg, device):
    """Autoregressive pre-training of HO-VMamba (Eq. 2)."""
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg.get("weight_decay", 0.05),
                            betas=(0.9, cfg.get("beta2", 0.95)))
    epochs = cfg["epochs"]
    total = epochs * len(loaders["train"])
    warm = int(cfg.get("warmup_epochs", 5) * len(loaders["train"]))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.get("amp", True) and device.type == "cuda")
    step, best = 0, float("inf")
    os.makedirs(cfg["out_dir"], exist_ok=True)

    for ep in range(epochs):
        model.train()
        meter, t0 = AvgMeter(), time.time()
        for batch in loaders["train"]:
            img = batch["image"].flatten(0, 1).to(device, non_blocking=True)
            lr = cosine_lr(opt, cfg["lr"], step, total, warm, cfg.get("min_lr", 0.0))
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                loss = model(img)["loss"]
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.get("clip_grad"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
            scaler.step(opt)
            scaler.update()
            meter.add({"loss": loss.detach(), "lr": lr})
            step += 1
        tr = meter.mean()

        va = AvgMeter()
        model.eval()
        with torch.no_grad():
            for batch in loaders["val"]:
                img = batch["image"].flatten(0, 1).to(device)
                va.add({"loss": model(img)["loss"]})
        v = va.mean().get("loss", float("nan"))
        print(f"[stage1] ep {ep + 1}/{epochs} train {tr['loss']:.4f} val {v:.4f} "
              f"lr {tr['lr']:.2e} ({time.time() - t0:.0f}s)", flush=True)

        if v < best:
            best = v
            torch.save({"model": model.state_dict(), "epoch": ep, "val_loss": v},
                       os.path.join(cfg["out_dir"], "stage1_best.pth"))
    return best


# ------------------------------------------------------------------- stages 2 & 3
def run_epoch(model, loader, opt, scaler, cfg, device, stage, step0, total, warm, train=True):
    model.train(train)
    if hasattr(model, "backbone"):
        model.backbone.eval()                      # frozen encoder stays in eval mode
    if getattr(model, "regional", None) is not None:
        model.regional.detector.eval()
    meter, step = AvgMeter(), step0
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            if train:
                lr = cosine_lr(opt, cfg["lr"], step, total, warm, cfg.get("min_lr", 0.0))
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                out = model(img, batch["report"], stage=stage)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(out["loss"]).backward()
                if cfg.get("clip_grad"):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in opt.param_groups for p in g["params"]], cfg["clip_grad"])
                scaler.step(opt)
                scaler.update()
                meter.add({"lr": lr})
        meter.add({k: v.detach() for k, v in out.items()})
        step += 1
    return meter.mean(), step


def trainable_state_dict(model, stage="generation"):
    """State dict restricted to the parameters this stage actually trains.

    A full save carries the frozen backbone, detector, ClinicalBERT and GPT-2 body -- all of
    which `build_rahvm` reloads from the pretrained directories anyway. Keeping only
    trainable tensors takes a generation-stage checkpoint from ~2.1 GB to ~0.7 GB (525M ->
    174M params), which matters across a 15-variant ablation sweep. Pass `save_full: true`
    in the stage config for a self-contained checkpoint instead.
    """
    keep = {id(p) for p in model.trainable_parameters(stage)}
    named = {id(p): n for n, p in model.named_parameters()}
    names = {named[i] for i in keep if i in named}
    # fitted feature-standardization buffers are not parameters but must travel with them
    stats = ("zm_mean", "zm_std", "feat_fitted", "regional.r_mean", "regional.r_std")
    return {k: v for k, v in model.state_dict().items() if k in names or k in stats}


def train_rahvm(model, loaders, cfg, device, stage="generation"):
    params = model.trainable_parameters(stage)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.01),
                            betas=(cfg.get("beta1", 0.9), cfg.get("beta2", 0.999)))
    n_tr = sum(p.numel() for p in params)
    print(f"[{stage}] trainable {n_tr / 1e6:.1f}M params over {len(loaders['train'].dataset)} "
          f"train / {len(loaders['val'].dataset)} val samples", flush=True)

    epochs, total = cfg["epochs"], cfg["epochs"] * len(loaders["train"])
    warm = min(cfg.get("warmup_steps", 1000), max(total // 10, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.get("amp", True) and device.type == "cuda")
    os.makedirs(cfg["out_dir"], exist_ok=True)
    best, step = float("inf"), 0

    for ep in range(epochs):
        t0 = time.time()
        tr, step = run_epoch(model, loaders["train"], opt, scaler, cfg, device, stage,
                             step, total, warm, train=True)
        va, _ = run_epoch(model, loaders["val"], opt, scaler, cfg, device, stage,
                          step, total, warm, train=False)
        msg = " ".join(f"{k}={v:.4f}" for k, v in tr.items() if k != "lr")
        vmsg = " ".join(f"{k}={v:.4f}" for k, v in va.items())
        print(f"[{stage}] ep {ep + 1}/{epochs} train[{msg}] val[{vmsg}] "
              f"({time.time() - t0:.0f}s)", flush=True)

        # "the final model is selected by lowest validation loss" (Sec. 3.2)
        if va["loss"] < best:
            best = va["loss"]
            sd = model.state_dict() if cfg.get("save_full") else \
                trainable_state_dict(model, stage)
            path = os.path.join(cfg["out_dir"], f"rahvm_{stage}_best.pth")
            torch.save({"model": sd, "epoch": ep, "val_loss": best, "stage": stage,
                        "cfg": cfg, "trainable_only": not cfg.get("save_full")}, path)
            print(f"  saved (val loss {best:.4f}, {os.path.getsize(path) / 1e6:.0f} MB)",
                  flush=True)
    return best


# ---------------------------------------------------------------------------- eval
@torch.no_grad()
def visual_dependence(model, batch, device):
    """Does the model's query output actually depend on the image?

    A vision-language model can reach a good validation loss while its cross-attention has
    collapsed, after which the decoder runs on the language prior alone. Neither the loss
    curve nor BLEU reveals this -- the generated text stays fluent and plausible. Comparing
    the query features for the real image against a blank one exposes it in one forward pass.

    Returns the relative change; values near 0 mean the image is being ignored.
    """
    img = batch["image"].to(device)
    q_real = model.query_features(model.encode_image(img))
    q_blank = model.query_features(model.encode_image(torch.zeros_like(img)))
    denom = q_real.abs().mean().clamp(min=1e-9)
    return float((q_real - q_blank).abs().mean() / denom)


@torch.no_grad()
def evaluate(model, loader, device, cfg=None, extras=(), save_to=None, limit=None):
    cfg = cfg or {}
    model.eval()
    gts, res, ids = [], [], []
    for batch in loader:
        hyp = model.generate(batch["image"].to(device),
                             max_new_tokens=cfg.get("max_new_tokens", 80),
                             num_beams=cfg.get("num_beams", 3))
        res += hyp
        gts += batch["report"]
        ids += batch["id"]
        if limit and len(res) >= limit:
            break
    if limit:
        gts, res, ids = gts[:limit], res[:limit], ids[:limit]
    scores = compute_all(gts, res, extras=extras)

    # Mode-collapse guard. An undertrained captioner often emits one constant sentence for
    # every image; BLEU/ROUGE/CIDEr still return finite, plausible-looking numbers, so the
    # collapse is invisible in the metric table. Two different ablation variants that both
    # collapse can even score bit-identically. Always read these alongside the metrics.
    uniq = len(set(res))
    scores["unique_preds"] = uniq
    scores["distinct_ratio"] = uniq / max(len(res), 1)
    if uniq <= max(2, 0.02 * len(res)):
        print(f"[eval] WARNING mode collapse: only {uniq} unique prediction(s) across "
              f"{len(res)} samples -- the NLG scores below are not meaningful.")

    try:
        vd = visual_dependence(model, next(iter(loader)), device)
        scores["visual_dependence"] = vd
        if vd < 1e-3:
            print(f"[eval] WARNING the query features barely change when the image is "
                  f"blanked (relative change {vd:.2e}). Cross-attention has collapsed and "
                  f"the decoder is running on the language prior; treat any claim about "
                  f"visual grounding as unsupported.")
    except Exception as e:
        print(f"[eval] visual-dependence check skipped ({type(e).__name__})")
    if save_to:
        os.makedirs(os.path.dirname(save_to) or ".", exist_ok=True)
        with open(save_to, "w", encoding="utf-8") as f:
            json.dump({"scores": scores,
                       "samples": [{"id": i, "gt": g, "pred": p}
                                   for i, g, p in zip(ids, gts, res)]}, f, indent=2)
    return scores, gts, res

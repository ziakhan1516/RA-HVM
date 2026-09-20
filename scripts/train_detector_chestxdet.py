"""Pre-train the Faster R-CNN (ResNet-34) region proposer on ChestX-Det (open substitute for VinDr).

The paper pretrains the detector on VinDr-CXR (credentialed access; no public checkpoint). ChestX-Det
(Deepwise, Apache-2.0) is an openly downloadable alternative: 3,578 NIH ChestX-ray14 images with
radiologist boxes for 13 thoracic abnormalities (3,025 train / 553 test). Architecture, optimizer and
schedule follow Sec. 3.2 (AdamW, lr 1e-4, batch 16); inputs are 224x224 [0, 1] images, matching
how RA-HVM runs the frozen detector (`model.detector_unnormalize: true`).

The 13 classes occupy indices 1..13 of the 15-way VinDr head, so the checkpoint loads into the
default `build_detector()` unchanged.

    python scripts/train_detector_chestxdet.py --root data/chestx_det --epochs 50 \
        --out checkpoints/pretrained/detector_chestxdet_resnet34.pth
    # Table 5 (detector quality): --fraction 0.25 / 0.5
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.models.region_branch import build_detector                  # noqa: E402

CLASSES = ["Atelectasis", "Calcification", "Cardiomegaly", "Consolidation", "Diffuse Nodule",
           "Effusion", "Emphysema", "Fibrosis", "Fracture", "Mass", "Nodule",
           "Pleural Thickening", "Pneumothorax"]
C2I = {c: i + 1 for i, c in enumerate(CLASSES)}


class ChestXDet(Dataset):
    def __init__(self, root, split, size=224, fraction=1.0, seed=0, train=False):
        recs = json.load(open(os.path.join(root, f"ChestX_Det_{split}.json")))
        if fraction < 1.0:
            rng = random.Random(seed)
            recs = rng.sample(recs, int(round(fraction * len(recs))))
        self.recs, self.dir, self.size, self.train = recs, os.path.join(root, split), size, train
        self.cache = os.path.join(root, f"cache{size}", split)
        os.makedirs(self.cache, exist_ok=True)

    def __len__(self):
        return len(self.recs)

    def _image(self, name):
        p = os.path.join(self.cache, name)
        if not os.path.exists(p):
            im = Image.open(os.path.join(self.dir, name)).convert("L")
            self._orig = im.size
            im.resize((self.size, self.size), Image.BILINEAR).save(p)
        return Image.open(p).convert("RGB")

    def __getitem__(self, i):
        r = self.recs[i]
        img = self._image(r["file_name"])
        s = self.size / 1024.0                     # ChestX-Det images are 1024 x 1024
        boxes = [[b[0] * s, b[1] * s, b[2] * s, b[3] * s] for b in r["boxes"]]
        labels = [C2I[c] for c in r["syms"]]
        keep = [k for k, b in enumerate(boxes) if b[2] > b[0] + 1 and b[3] > b[1] + 1]
        t = TF.to_tensor(img)
        if self.train:                            # mild photometric jitter; no flips (laterality)
            t = TF.adjust_brightness(t, 0.85 + 0.3 * random.random())
            t = TF.adjust_contrast(t, 0.85 + 0.3 * random.random()).clamp(0, 1)
        return t, {"boxes": torch.tensor([boxes[k] for k in keep], dtype=torch.float32).reshape(-1, 4),
                   "labels": torch.tensor([labels[k] for k in keep], dtype=torch.int64)}


def collate(b):
    return tuple(zip(*b))


def iou(a, b):
    x0, y0 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x1, y1 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])          # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


@torch.no_grad()
def evaluate(model, dl, device, thr=0.5):
    """VOC-style mAP@0.5 over classes present in the test set, and class-agnostic recall@50."""
    model.eval()
    dets = {c: [] for c in range(1, len(CLASSES) + 1)}
    npos = {c: 0 for c in dets}
    hit50 = tot = 0
    for imgs, tg in dl:
        out = model([i.to(device) for i in imgs])
        for o, t in zip(out, tg):
            gb, gl = t["boxes"].numpy(), t["labels"].numpy()
            pb, ps, pl = o["boxes"].cpu().numpy(), o["scores"].cpu().numpy(), o["labels"].cpu().numpy()
            tot += len(gb)
            if len(gb) and len(pb):
                hit50 += int((iou(gb, pb[:50]).max(1) >= thr).sum())
            for c in dets:
                g = gb[gl == c]
                npos[c] += len(g)
                used = np.zeros(len(g), bool)
                m = pl == c
                for b, s in sorted(zip(pb[m], ps[m]), key=lambda z: -z[1]):
                    ok = False
                    if len(g):
                        ov = iou(b[None], g)[0]
                        j = int(ov.argmax())
                        if ov[j] >= thr and not used[j]:
                            used[j], ok = True, True
                    dets[c].append((s, ok))
    aps = {}
    for c, d in dets.items():
        if npos[c] == 0:
            continue
        d.sort(key=lambda z: -z[0])
        tp = np.cumsum([x[1] for x in d]) if d else np.zeros(1)
        fp = np.cumsum([not x[1] for x in d]) if d else np.zeros(1)
        rec, prec = tp / npos[c], tp / np.maximum(tp + fp, 1e-9)
        ap = 0.0
        for r in np.linspace(0, 1, 101):                      # 101-point interpolation
            p = prec[rec >= r]
            ap += (p.max() if len(p) else 0.0) / 101
        aps[CLASSES[c - 1]] = float(ap)
    return {"mAP50": float(np.mean(list(aps.values()))), "recall50": hit50 / max(tot, 1),
            "AP50_per_class": aps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/chestx_det")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--out", default="checkpoints/pretrained/detector_chestxdet_resnet34.pth")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    device = torch.device(a.device)
    tr = ChestXDet(a.root, "train", a.image_size, a.fraction, train=True)
    te = ChestXDet(a.root, "test", a.image_size)
    dl = DataLoader(tr, a.batch_size, shuffle=True, collate_fn=collate, num_workers=8)
    dt = DataLoader(te, 16, shuffle=False, collate_fn=collate, num_workers=8)
    # box_score_thresh 0 / 50 detections: the same configuration RA-HVM runs it in
    model = build_detector(pretrained_backbone=True, trainable_layers=5,
                           min_size=a.image_size, max_size=a.image_size).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    print(f"[detector] ChestX-Det {len(tr)} train ({a.fraction:.0%}) / {len(te)} test, "
          f"{len(CLASSES)} classes, {a.epochs} epochs", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res = {}
    for ep in range(a.epochs):
        model.train()
        tot = n = 0
        for imgs, targets in dl:
            imgs = [i.to(device) for i in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(imgs, targets).values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            n += 1
        sched.step()
        msg = f"[detector] ep {ep + 1}/{a.epochs} loss {tot / max(n, 1):.4f}"
        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:
            res = evaluate(model, dt, device)
            msg += f"  test mAP@0.5 {res['mAP50']:.4f}  recall@50 {res['recall50']:.4f}"
        print(msg, flush=True)
    torch.save({"model": model.state_dict(), "classes": ["__background__"] + CLASSES,
                "fraction": a.fraction, "test": res}, a.out)
    json.dump(res, open(os.path.splitext(a.out)[0] + "_test.json", "w"), indent=2)
    print(json.dumps(res, indent=1))
    print(f"[detector] saved -> {a.out}")


if __name__ == "__main__":
    main()

"""Pre-train the Faster R-CNN (ResNet-34) region proposer on VinDr-CXR (paper Sec. 2.1.2).

The paper reports 0.412 mAP@0.5 and 0.784 recall@50 on the VinDr-CXR test set after
50 epochs (AdamW, lr 1e-4, batch 16), after which the detector is frozen and used as a
fixed region-proposal module.

No VinDr-CXR detector checkpoint has been publicly released, so this script reproduces
that stage. VinDr-CXR must be obtained from PhysioNet (credentialed access):
https://physionet.org/content/vindr-cxr/ -- it is not downloaded here.

Expected layout:
    <root>/train/*.dicom|*.png
    <root>/annotations/annotations_train.csv   # image_id,class_name,rad_id,x_min,y_min,x_max,y_max

    python scripts/train_detector_vindr.py --root /data/vindr-cxr --epochs 50 \
        --out checkpoints/pretrained/detector_vindr_resnet34.pth
"""
import argparse
import os
import sys

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.models.region_branch import VINDR_CLASSES, build_detector   # noqa: E402


class VinDrDetection(Dataset):
    """VinDr-CXR boxes. Rows with class 'No finding' carry no boxes and are kept as
    negatives (an empty target), which torchvision's Faster R-CNN handles."""

    def __init__(self, root, split="train", image_size=224, ann_csv=None):
        import pandas as pd
        self.root = root
        self.img_dir = os.path.join(root, split)
        ann = ann_csv or os.path.join(root, "annotations", f"annotations_{split}.csv")
        df = pd.read_csv(ann)
        self.cls2idx = {c: i for i, c in enumerate(VINDR_CLASSES)}
        df = df[df["class_name"].isin(self.cls2idx) | (df["class_name"] == "No finding")]
        self.groups = list(df.groupby("image_id"))
        self.image_size = image_size

    def __len__(self):
        return len(self.groups)

    def _find(self, image_id):
        for ext in (".png", ".jpg", ".jpeg", ".dicom", ".dcm"):
            p = os.path.join(self.img_dir, image_id + ext)
            if os.path.isfile(p):
                return p
        raise FileNotFoundError(f"{image_id} not found under {self.img_dir}")

    def __getitem__(self, i):
        image_id, rows = self.groups[i]
        path = self._find(image_id)
        if path.endswith((".dicom", ".dcm")):
            import pydicom
            import numpy as np
            arr = pydicom.dcmread(path).pixel_array.astype("float32")
            arr = (arr - arr.min()) / (np.ptp(arr) + 1e-6) * 255
            img = Image.fromarray(arr.astype("uint8")).convert("RGB")
        else:
            img = Image.open(path).convert("RGB")
        W, H = img.size
        s = self.image_size
        img = img.resize((s, s))

        boxes, labels = [], []
        for _, r in rows.iterrows():
            if r["class_name"] == "No finding" or any(
                    (r.get(k) is None) or (r[k] != r[k]) for k in
                    ("x_min", "y_min", "x_max", "y_max")):
                continue
            x0, y0, x1, y1 = (float(r["x_min"]) * s / W, float(r["y_min"]) * s / H,
                              float(r["x_max"]) * s / W, float(r["y_max"]) * s / H)
            if x1 > x0 + 1 and y1 > y0 + 1:
                boxes.append([x0, y0, x1, y1])
                labels.append(self.cls2idx[r["class_name"]])

        import torchvision.transforms.functional as TF
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([i]),
        }
        return TF.to_tensor(img), target


def collate(b):
    return tuple(zip(*b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="VinDr-CXR root directory")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out", default="checkpoints/pretrained/detector_vindr_resnet34.pth")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    device = torch.device(a.device)
    ds = VinDrDetection(a.root, "train", a.image_size)
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=True, collate_fn=collate,
                    num_workers=a.num_workers)
    model = build_detector(pretrained_backbone=True, trainable_layers=5,
                           min_size=a.image_size, max_size=a.image_size).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    print(f"[detector] {len(ds)} images, {len(VINDR_CLASSES) - 1} classes, {a.epochs} epochs")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    for ep in range(a.epochs):
        model.train()
        tot = n = 0
        for imgs, targets in dl:
            imgs = [i.to(device) for i in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            losses = model(imgs, targets)
            loss = sum(losses.values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.detach().item()
            n += 1
        sched.step()
        print(f"[detector] ep {ep + 1}/{a.epochs} loss {tot / max(n, 1):.4f}", flush=True)
        torch.save({"model": model.state_dict(), "epoch": ep, "classes": VINDR_CLASSES}, a.out)
    print(f"[detector] saved -> {a.out}\nPoint model.detector_ckpt at it in your config.")


if __name__ == "__main__":
    main()

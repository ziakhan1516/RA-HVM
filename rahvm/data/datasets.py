"""Datasets for RA-HVM.

Two sources are supported:

* ``ParquetXrayDataset``  - a self-contained HuggingFace parquet with images embedded as
  bytes (used by ``data/iu_xray_small``). No image folder needed, so it works as a
  smoke-test set out of the box.
* ``R2GenJsonDataset``    - the annotation.json layout used by R2Gen / R2GenGPT for the
  full IU X-Ray, MIMIC-CXR and CheXpert Plus benchmarks, i.e. the splits the paper
  reports on (Sec. 3.1).

Both yield the same dict so the training code does not care which is in use.
Report preprocessing follows R2Gen (Chen et al., 2020) as stated in Sec. 3.1: the
*Findings* section is the target, lowercased and tokenized, with non-finding fields
(Indication, History, Comparison, Impression) removed.
"""
import io
import json
import os
import re

import torch
from PIL import Image
from torch.utils.data import Dataset

try:
    from torchvision import transforms
except Exception:  # pragma: no cover
    transforms = None

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_SECTION_RE = re.compile(
    r"\b(indication|history|comparison|impression|technique|reason for exam(?:ination)?)\s*:",
    flags=re.I,
)
_FINDINGS_RE = re.compile(r"\bfindings\s*:", flags=re.I)


def clean_report(text: str) -> str:
    """R2Gen-style cleaning: keep Findings, drop other sections, lowercase, normalize."""
    if not text:
        return ""
    t = text.replace("\n", " ")
    m = _FINDINGS_RE.search(t)
    if m:                                  # take everything after 'FINDINGS:' ...
        t = t[m.end():]
        nxt = _SECTION_RE.search(t)
        if nxt:                            # ... up to the next section header
            t = t[: nxt.start()]
    else:
        nxt = _SECTION_RE.search(t)
        if nxt and nxt.start() == 0:
            t = ""
    t = t.lower()
    t = re.sub(r"[^a-z0-9\.,:;?!/\- ]", " ", t)   # 'XXXX' de-identification tokens survive as 'xxxx'
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s+([.,;:!?])", r"\1", t)
    return t


def build_transform(image_size=224, train=True):
    if transforms is None:
        raise ImportError("torchvision is required for the image transforms")
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomCrop(image_size, padding=8, padding_mode="reflect"),
            transforms.RandomHorizontalFlip(0.0),   # off: laterality is clinically meaningful
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class _Base(Dataset):
    def __init__(self, image_size=224, train=True, num_images=1, max_words=100):
        self.tf = build_transform(image_size, train)
        self.num_images = num_images
        self.max_words = max_words

    def _prep(self, pil):
        return self.tf(pil.convert("RGB"))

    def _pack(self, images, report, idx, study_id=None):
        """images: list of PIL. Returns (num_images, 3, H, W) stacked tensor."""
        imgs = [self._prep(im) for im in images[: self.num_images]]
        while len(imgs) < self.num_images:          # duplicate if a view is missing
            imgs.append(imgs[-1].clone())
        rep = " ".join(clean_report(report).split()[: self.max_words])
        return {
            "image": torch.stack(imgs, 0),
            "report": rep,
            "idx": idx,
            "id": study_id if study_id is not None else str(idx),
        }


class ParquetXrayDataset(_Base):
    """HuggingFace parquet with an embedded-image column (simwit/iu-xray layout)."""

    def __init__(self, parquet_path, split="train", splits=(0.7, 0.1, 0.2), seed=42,
                 image_size=224, train=True, num_images=1, max_words=100,
                 text_field="findings", limit=None):
        super().__init__(image_size, train, num_images, max_words)
        import pandas as pd

        df = pd.read_parquet(parquet_path)
        if text_field not in df.columns:
            text_field = "report"
        df = df[df[text_field].fillna("").str.strip().str.len() > 0].reset_index(drop=True)

        g = torch.Generator().manual_seed(seed)
        order = torch.randperm(len(df), generator=g).tolist()
        n = len(df)
        n_tr, n_va = int(splits[0] * n), int(splits[1] * n)
        cut = {"train": order[:n_tr],
               "val": order[n_tr:n_tr + n_va],
               "test": order[n_tr + n_va:],
               "all": order}[split]
        if limit:
            cut = cut[:limit]
        self.df, self.rows, self.text_field = df, cut, text_field

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.df.iloc[self.rows[i]]
        img = Image.open(io.BytesIO(r["image"]["bytes"]))
        return self._pack([img], r[self.text_field], i, study_id=str(self.rows[i]))


class R2GenJsonDataset(_Base):
    """R2Gen annotation.json layout: {split: [{id, report, image_path: [...]}, ...]}."""

    def __init__(self, ann_path, image_root, split="train", image_size=224, train=True,
                 num_images=2, max_words=100, limit=None):
        super().__init__(image_size, train, num_images, max_words)
        with open(ann_path, "r", encoding="utf-8") as f:
            ann = json.load(f)
        self.recs = ann[split]
        if limit:
            self.recs = self.recs[:limit]
        self.image_root = image_root

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        paths = r["image_path"] if isinstance(r["image_path"], list) else [r["image_path"]]
        imgs = [Image.open(os.path.join(self.image_root, p)) for p in paths[: self.num_images]]
        return self._pack(imgs, r["report"], i, study_id=str(r.get("id", i)))


class JsonlXrayDataset(_Base):
    """One JSON object per line: {"images": [...], "response": "<report>"}.

    This is the layout of the `dz-osamu/IU-Xray` release, which ships the standard R2Gen
    IU X-Ray split (2069 / 296 / 590 studies, two views each). Image paths in the file are
    absolute-looking prefixes, so only the trailing `<study>/<n>.png` is used and resolved
    against `image_root`.
    """

    def __init__(self, jsonl_path, image_root, image_size=224, train=True, num_images=2,
                 max_words=100, limit=None, text_field="response"):
        super().__init__(image_size, train, num_images, max_words)
        with open(jsonl_path, "r", encoding="utf-8") as f:
            self.recs = [json.loads(line) for line in f if line.strip()]
        if limit:
            self.recs = self.recs[:limit]
        self.image_root = image_root
        self.text_field = text_field

    def __len__(self):
        return len(self.recs)

    def _resolve(self, p):
        parts = p.replace("\\", "/").strip("/").split("/")
        return os.path.join(self.image_root, *parts[-2:])     # <study>/<n>.png

    def __getitem__(self, i):
        r = self.recs[i]
        paths = r["images"][: self.num_images]
        imgs = [Image.open(self._resolve(p)) for p in paths]
        return self._pack(imgs, r[self.text_field], i, study_id=paths[0].split("/")[-2])


def collate(batch):
    return {
        "image": torch.stack([b["image"] for b in batch], 0),   # (B, V, 3, H, W)
        "report": [b["report"] for b in batch],
        "idx": torch.tensor([b["idx"] for b in batch]),
        "id": [b["id"] for b in batch],
    }


def build_dataset(cfg, split, train=None):
    """cfg keys: type, parquet/ann_path+image_root, image_size, num_images, max_words, limit."""
    train = (split == "train") if train is None else train
    kind = cfg.get("type", "parquet")
    common = dict(image_size=cfg.get("image_size", 224), train=train,
                  num_images=cfg.get("num_images", 1), max_words=cfg.get("max_words", 100),
                  limit=cfg.get("limit"))
    if kind == "parquet":
        return ParquetXrayDataset(cfg["parquet"], split=split, seed=cfg.get("seed", 42),
                                  splits=tuple(cfg.get("splits", (0.7, 0.1, 0.2))),
                                  text_field=cfg.get("text_field", "findings"), **common)
    if kind == "r2gen":
        return R2GenJsonDataset(cfg["ann_path"], cfg["image_root"], split=split, **common)
    if kind == "jsonl":
        return JsonlXrayDataset(cfg["jsonl"][split], cfg["image_root"],
                                text_field=cfg.get("text_field", "response"), **common)
    raise ValueError(f"unknown dataset type {kind}")

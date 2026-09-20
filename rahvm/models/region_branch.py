"""Stage 2: detector-guided regional feature extraction + Region Enhancement.

Paper Sec. 2.1.2:

    F_det = f_ResNet34(I)
    B = f_RPN(F_det),  B = {(b_i, s_i)}_{i=1..N_b}                      (Eq. 3)
    r_i = RoIPool(F_det, b_i) in R^D,  R = {r_1..r_m} in R^{m x D}      (Eq. 4)
    H_j(R) = Softmax(Q_j K_j^T / sqrt(d_k)) V_j,
    R_rel = Concat(H_1..H_h) W^O                                        (Eq. 5)
    R_trans = MLP(R) + R
    Z_r = R_rel (+) R_trans in R^{m x 2D}                                (Eq. 6)

The detector is a Faster R-CNN with a ResNet-34 backbone, pretrained on VinDr-CXR and then
*frozen* (backbone, RPN and ROI head) as a fixed region-proposal module. After NMS a fixed
top-m = 50 proposals are kept, so no padding or masking is needed downstream.

No VinDr-CXR-pretrained ResNet-34 Faster R-CNN has been publicly released, so
``build_detector`` constructs the architecture the paper specifies with an ImageNet-
initialized ResNet-34 and loads VinDr weights from ``ckpt`` when one is supplied.
``scripts/train_detector_vindr.py`` reproduces that pretraining stage.
"""
import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FasterRCNN
from torchvision.ops import MultiScaleRoIAlign

# The 14 thoracic abnormality classes of VinDr-CXR, + background at index 0.
VINDR_CLASSES = [
    "__background__", "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Consolidation", "ILD", "Infiltration", "Lung Opacity", "Nodule/Mass", "Other lesion",
    "Pleural effusion", "Pleural thickening", "Pneumothorax", "Pulmonary fibrosis",
]


def build_detector(num_classes=len(VINDR_CLASSES), ckpt=None, pretrained_backbone=True,
                   trainable_layers=3, box_score_thresh=0.0, box_nms_thresh=0.5,
                   box_detections_per_img=50, min_size=224, max_size=224):
    """Faster R-CNN + ResNet-34/FPN, per Sec. 2.1.2.

    box_score_thresh is 0 so that exactly `box_detections_per_img` (m=50) proposals
    survive NMS even on images with few confident findings.
    """
    weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained_backbone else None
    backbone = resnet_fpn_backbone(backbone_name="resnet34", weights=weights,
                                  trainable_layers=trainable_layers)
    roi_pooler = MultiScaleRoIAlign(featmap_names=["0", "1", "2", "3"],
                                    output_size=7, sampling_ratio=2)
    model = FasterRCNN(backbone, num_classes=num_classes, box_roi_pool=roi_pooler,
                       box_score_thresh=box_score_thresh, box_nms_thresh=box_nms_thresh,
                       box_detections_per_img=box_detections_per_img,
                       min_size=min_size, max_size=max_size)
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("model", sd.get("state_dict", sd))
        info = model.load_state_dict(sd, strict=False)
        print(f"[detector] loaded {ckpt}: missing={len(info.missing_keys)} "
              f"unexpected={len(info.unexpected_keys)}")
    return model


class RegionEnhancement(nn.Module):
    """Eq. 5-6: multi-head self-attention over R, in parallel with a residual MLP.

    Returns Z_r in R^{m x 2D}: the two branches are concatenated along the feature dim.
    """

    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_in = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
        )
        self.norm_rel = nn.LayerNorm(dim)
        self.norm_trans = nn.LayerNorm(dim)

    def forward(self, R):
        """R: (B, m, D) -> Z_r: (B, m, 2D)"""
        x = self.norm_in(R)
        R_rel, _ = self.attn(x, x, x, need_weights=False)   # inter-region dependencies
        R_trans = self.mlp(x) + R                            # residual MLP refinement
        return torch.cat([self.norm_rel(R_rel), self.norm_trans(R_trans)], dim=-1)


class RegionalBranch(nn.Module):
    """Frozen detector -> top-m RoI descriptors -> Region Enhancement -> Z_r (B, m, 2D)."""

    def __init__(self, detector=None, num_proposals=50, num_heads=8, freeze=True,
                 out_dim=None, detector_ckpt=None, region_source="detector",
                 unnormalize_input=False):
        super().__init__()
        # The RA-HVM loader ImageNet-normalizes images, and torchvision's Faster R-CNN
        # normalizes again internally. A detector pretrained on [0, 1] images (as
        # train_detector_*.py do) must get [0, 1] input here too; set True for such a ckpt.
        # False keeps the original behaviour of runs made before this flag existed.
        self.unnormalize_input = unnormalize_input
        self.register_buffer("_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
                             persistent=False)
        self.detector = detector if detector is not None else build_detector(
            ckpt=detector_ckpt, box_detections_per_img=num_proposals)
        self.m = num_proposals
        self.frozen = freeze
        # Where the m regions come from. "detector" is the paper's design; "random" and
        # "saliency" are controls that keep RoI pooling and Region Enhancement intact, so a
        # difference isolates *where the regions are* from the benefit of having m extra
        # pooled tokens at all.
        assert region_source in ("detector", "random", "saliency"), region_source
        self.region_source = region_source
        if freeze:
            self.detector.eval()
            for p in self.detector.parameters():
                p.requires_grad_(False)

        # RoI descriptor width D: the box head output (representation_size), 1024 by default.
        self.D = getattr(self.detector.roi_heads.box_head, "fc7").out_features
        self.enhance = RegionEnhancement(self.D, num_heads=num_heads)
        self.out_dim = out_dim or 2 * self.D
        # fixed per-channel standardization of R, fitted by RAHVM.fit_feature_stats
        self.register_buffer("r_mean", torch.zeros(self.D))
        self.register_buffer("r_std", torch.ones(self.D))

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.detector.eval()          # keep BN/anchor behaviour fixed
        return self

    @torch.no_grad()
    def _propose(self, images):
        """Run backbone + RPN + NMS, return exactly m boxes per image."""
        det = self.detector
        if self.unnormalize_input:
            images = (images * self._std + self._mean).clamp(0, 1)
        original_sizes = [tuple(img.shape[-2:]) for img in images]
        img_list, _ = det.transform(list(images))
        feats = det.backbone(img_list.tensors)

        if self.region_source == "random":
            boxes = [self._random_boxes(sz, feats["0"].device) for sz in img_list.image_sizes]
            return feats, img_list, boxes, original_sizes
        if self.region_source == "saliency":
            boxes = [self._saliency_boxes(feats["0"][i], sz)
                     for i, sz in enumerate(img_list.image_sizes)]
            return feats, img_list, boxes, original_sizes

        proposals, _ = det.rpn(img_list, feats, None)
        dets, _ = det.roi_heads(feats, proposals, img_list.image_sizes, None)

        boxes = []
        for d, size in zip(dets, img_list.image_sizes):
            b = d["boxes"]
            if b.shape[0] == 0:                                  # no detection: whole image
                b = torch.tensor([[0.0, 0.0, size[1] - 1.0, size[0] - 1.0]],
                                 device=b.device, dtype=torch.float32)
            if b.shape[0] < self.m:                              # pad by repeating top boxes
                reps = (self.m + b.shape[0] - 1) // b.shape[0]
                b = b.repeat(reps, 1)
            boxes.append(b[: self.m])
        return feats, img_list, boxes, original_sizes

    def _saliency_boxes(self, feat, size, scales=(0.18, 0.30)):
        """Detector-free region proposals from backbone feature saliency.

        Answers the "what if the detector were replaced by a simpler candidate?" ablation:
        saliency is the per-location activation magnitude of the highest-resolution FPN map,
        and the top-m peaks become box centres at two scales. No RPN, no ROI head, no
        detection supervision -- only the ImageNet backbone's response.
        """
        H, W = size
        sal = feat.abs().mean(0)                              # (h, w)
        h, w = sal.shape
        k = min(self.m, h * w)
        flat = sal.flatten()
        idx = torch.topk(flat, k).indices
        cy = (idx // w).float() / max(h - 1, 1) * H
        cx = (idx % w).float() / max(w - 1, 1) * W
        boxes = []
        for si, s in enumerate(scales):
            bw, bh = s * W, s * H
            b = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=1)
            boxes.append(b)
        b = torch.cat(boxes, dim=0)[: self.m]
        if b.shape[0] < self.m:                               # pad by repeating
            b = b.repeat((self.m + b.shape[0] - 1) // b.shape[0], 1)[: self.m]
        b[:, 0::2] = b[:, 0::2].clamp(0, W - 1)
        b[:, 1::2] = b[:, 1::2].clamp(0, H - 1)
        return b.to(feat.device)

    def _random_boxes(self, size, device):
        """m uniformly sampled boxes with sane extents, for the Table 5 random-proposal row."""
        H, W = size
        cx = torch.rand(self.m, device=device) * W
        cy = torch.rand(self.m, device=device) * H
        bw = (0.1 + 0.4 * torch.rand(self.m, device=device)) * W
        bh = (0.1 + 0.4 * torch.rand(self.m, device=device)) * H
        b = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], dim=1)
        b[:, 0::2] = b[:, 0::2].clamp(0, W - 1)
        b[:, 1::2] = b[:, 1::2].clamp(0, H - 1)
        return b

    def roi_features(self, images, return_boxes=False):
        """images: (B, 3, H, W) -> R (B, m, D), the frozen RoI descriptors of Eq. 4."""
        det = self.detector
        ctx = torch.no_grad() if self.frozen else torch.enable_grad()
        with ctx:
            feats, img_list, boxes, _ = self._propose(images)
            pooled = det.roi_heads.box_roi_pool(feats, boxes, img_list.image_sizes)  # Eq. 4
            R = det.roi_heads.box_head(pooled)                   # (B*m, D)
        R = R.view(len(boxes), self.m, self.D).detach() if self.frozen else \
            R.view(len(boxes), self.m, self.D)
        return (R, boxes) if return_boxes else R

    def forward(self, images, return_boxes=False):
        """images: (B, 3, H, W) normalized tensor -> Z_r (B, m, 2D)."""
        R, boxes = self.roi_features(images, return_boxes=True)
        Z_r = self.enhance((R - self.r_mean) / self.r_std)      # Eq. 5-6
        return (Z_r, boxes) if return_boxes else Z_r

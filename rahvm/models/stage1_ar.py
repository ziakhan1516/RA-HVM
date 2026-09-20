"""Stage 1: autoregressive pre-training of HO-VMamba (paper Sec. 2.1.1).

    t_hat_{i+1} = g_Theta(t_{<=i})                                        (Eq. 1)
    L_AR = 1/(N-1) * sum_{i=1..N-1} || t_hat_{i+1} - t_{i+1} ||_2^2       (Eq. 2)

The VSS scan is unidirectional along the Hilbert order, so position i never sees i+1 and
the objective is strictly autoregressive. Random token masking is applied as extra
regularization, as the paper states.

On the regression target
------------------------
Eq. 2 regresses onto the *token* t_{i+1}, which is produced by the same patch-embedding
layer being trained -- a constant embedding would drive the loss to zero. Two guards are
offered:

``target="token"``   the paper's formulation; the target is detached and passed through a
                     non-affine LayerNorm so the trivial constant solution is not a
                     minimum of the normalized objective (this is what ARM/MAE do for
                     their feature targets).
``target="pixel"``   regress normalized raw patch pixels instead. Collapse-free by
                     construction, and what ARM actually uses. Recommended when
                     pre-training from scratch.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.hilbert import order_index


class ARHead(nn.Module):
    """g_Theta: contextual representation -> next-token space."""

    def __init__(self, dim, out_dim, hidden=None, depth=2):
        super().__init__()
        hidden = hidden or dim
        layers, d = [], dim
        for _ in range(depth - 1):
            layers += [nn.Linear(d, hidden), nn.GELU()]
            d = hidden
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.net(self.norm(x))


class HOVMambaAR(nn.Module):
    """HO-VMamba + next-token regression head."""

    def __init__(self, backbone, target="token", mask_ratio=0.15, head_depth=2):
        super().__init__()
        self.backbone = backbone
        self.target = target
        self.mask_ratio = mask_ratio
        self.patch_size = backbone.patch_embed.patch_size
        out_dim = backbone.embed_dim if target == "token" else 3 * self.patch_size ** 2
        self.head = ARHead(backbone.embed_dim, out_dim, depth=head_depth)

    # ---------------------------------------------------------------- targets
    def _pixel_targets(self, img):
        """Per-patch normalized RGB pixels, in Hilbert order -> (B, N, 3*p*p)."""
        p = self.patch_size
        B, C, H, W = img.shape
        x = img.reshape(B, C, H // p, p, W // p, p)
        x = x.permute(0, 2, 4, 3, 5, 1).reshape(B, (H // p) * (W // p), p * p * C)
        mu, var = x.mean(-1, keepdim=True), x.var(-1, keepdim=True)
        x = (x - mu) / (var + 1e-6).sqrt()
        perm, _ = order_index(self.backbone.patch_order, H // p, W // p, device=img.device)
        return x.index_select(1, perm)

    def _token_targets(self, img):
        """Hilbert-ordered patch tokens, detached and LayerNorm'd -> (B, N, d)."""
        with torch.no_grad():
            t, _ = self.backbone.embed(img)
        return F.layer_norm(t.detach(), (t.shape[-1],))

    # ---------------------------------------------------------------- forward
    def forward(self, img):
        tgt = self._token_targets(img) if self.target == "token" else self._pixel_targets(img)
        h = self.backbone(img, mask_ratio=self.mask_ratio)     # (B, N, d), causal
        pred = self.head(h)                                    # t_hat_{i+1} from t_{<=i}
        # position i predicts token i+1  ->  align pred[:, :-1] with target[:, 1:]
        loss = F.mse_loss(pred[:, :-1], tgt[:, 1:])
        return {"loss": loss, "pred": pred, "target": tgt}

"""HO-VMamba: Hilbert-Ordered Vision Mamba backbone (paper Sec. 2.1.1 / 2.1.3).

An image is split into 16x16 patches (14x14 grid, N=196 for 224x224), each embedded by a
conv layer to R^d, reordered along a generalized Hilbert curve, and processed by a stack of
*unidirectional* VSS blocks. Layer/parameter names mirror ARM (OliverRensu/ARM) so that
ARM-PT-{B,L}.pth loads directly as radiology-agnostic initialization.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from .selective_scan import causal_depthwise_conv1d, selective_scan
from ..utils.hilbert import order_index


# --------------------------------------------------------------------------------------
def get_2d_sincos_pos_embed(embed_dim, grid_size):
    """Fixed 2D sin-cos positional embedding, row-major -> (grid_size**2, embed_dim)."""
    gh = torch.arange(grid_size, dtype=torch.float32)
    gw = torch.arange(grid_size, dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(gw, gh, indexing="ij"), dim=0)
    grid = grid.reshape(2, 1, grid_size, grid_size)

    def emb_1d(dim, pos):
        omega = torch.arange(dim // 2, dtype=torch.float32) / (dim / 2.0)
        omega = 1.0 / 10000 ** omega
        out = torch.einsum("m,d->md", pos.reshape(-1), omega)
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

    eh = emb_1d(embed_dim // 2, grid[0])
    ew = emb_1d(embed_dim // 2, grid[1])
    return torch.cat([eh, ew], dim=1)


class PatchEmbed(nn.Module):
    """phi(p_i): non-overlapping 16x16 patches -> R^embed_dim, via a strided conv."""

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=1024):
        super().__init__()
        self.img_size, self.patch_size = img_size, patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)                      # (B, D, H', W')
        return x.flatten(2).transpose(1, 2)   # (B, N, D) row-major


class SwiGLU(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(in_features, hidden_features)
        self.act = nn.SiLU()
        self.ffn_ln = nn.Identity()
        self.w3 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.w3(self.ffn_ln(self.act(self.w1(x)) * self.w2(x))))


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x.div(keep) * x.new_empty(shape).bernoulli_(keep)


class Mamba(nn.Module):
    """Unidirectional selective SSM mixer (S6).

    Parameter names match the mamba_simple.Mamba used by ARM, so ARM checkpoints load
    without remapping.
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=1, dt_rank="auto",
                 dt_min=0.001, dt_max=0.1, dt_init="random", dt_scale=1.0,
                 dt_init_floor=1e-4, conv_bias=True, bias=False, scan_backend="auto"):
        super().__init__()
        self.d_model, self.d_state, self.d_conv, self.expand = d_model, d_state, d_conv, expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.scan_backend = scan_backend

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=d_conv,
                                groups=self.d_inner, padding=d_conv - 1, bias=conv_bias)
        self.activation = "silu"
        self.act = nn.SiLU()
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        else:
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus

        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=self.d_inner)
        self.A_log = nn.Parameter(torch.log(A.contiguous()))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, hidden_states):
        """(B, L, D) -> (B, L, D). Strictly causal along L, i.e. the Hilbert order."""
        _, L, _ = hidden_states.shape
        xz = self.in_proj(hidden_states).transpose(1, 2)          # (B, 2*d_inner, L)
        x, z = xz.chunk(2, dim=1)
        A = -torch.exp(self.A_log.float())                        # (d_inner, d_state)

        x = causal_depthwise_conv1d(x, self.conv1d.weight, self.conv1d.bias, self.activation)

        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
        dt, Bm, Cm = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = rearrange(self.dt_proj(dt), "(b l) d -> b d l", l=L)
        Bm = rearrange(Bm, "(b l) n -> b n l", l=L).contiguous()
        Cm = rearrange(Cm, "(b l) n -> b n l", l=L).contiguous()

        y = selective_scan(x, dt, A, Bm, Cm, D=self.D.float(),
                           delta_bias=self.dt_proj.bias.float(), delta_softplus=True,
                           backend=self.scan_backend)
        y = y * F.silu(z)                                          # gated state update
        return self.out_proj(rearrange(y, "b d l -> b l d"))


class VSSBlock(nn.Module):
    """Add -> LN -> Mamba mixer -> Add -> LN -> SwiGLU MLP (the ARM block layout)."""

    def __init__(self, dim, drop_path=0.0, scan_backend="auto", **ssm_cfg):
        super().__init__()
        self.mixer = Mamba(dim, expand=1, scan_backend=scan_backend, **ssm_cfg)
        self.mlp = SwiGLU(dim, dim * 4 * 2 // 3)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        x = x + self.drop_path(self.mixer(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class HOVMamba(nn.Module):
    """Hilbert-Ordered Vision Mamba encoder.

    forward(img) -> (B, N, d) token sequence in Hilbert order (Eq. 7, Z_m).
    Pass restore=True to map tokens back to row-major grid order.
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=1024, depth=24,
                 d_state=16, drop_path_rate=0.0, patch_order="hilbert", scan_backend="auto",
                 final_norm=True, grad_checkpointing=False):
        super().__init__()
        self.embed_dim = self.num_features = embed_dim
        self.depth = depth
        self.patch_order = patch_order
        # The pure-PyTorch chunked scan keeps a (B, d, chunk, chunk, n) tensor live per
        # block, so activation memory dominates when the backbone is trained (stage 1).
        # Recomputing blocks in backward trades ~30% time for a large memory saving.
        self.grad_checkpointing = grad_checkpointing
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.grid_size = self.patch_embed.grid_size
        self.num_patches = self.patch_embed.num_patches

        self.pos_embed = nn.Parameter(
            get_2d_sincos_pos_embed(embed_dim, self.grid_size).unsqueeze(0), requires_grad=False)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.layers = nn.ModuleList(
            [VSSBlock(embed_dim, drop_path=dpr[i], d_state=d_state, scan_backend=scan_backend)
             for i in range(depth)])
        self.norm_f = nn.LayerNorm(embed_dim) if final_norm else nn.Identity()
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def order(self, device):
        return order_index(self.patch_order, self.grid_size, self.grid_size, device=device)

    def embed(self, x):
        """Image -> Hilbert-ordered token sequence T_H (before any VSS block)."""
        t = self.patch_embed(x) + self.pos_embed          # row-major, 2D position retained
        perm, inv = self.order(t.device)
        return t.index_select(1, perm), inv               # T_H, inverse index

    def forward(self, x, restore=False, return_hidden=False, mask_ratio=0.0):
        t, inv = self.embed(x)
        if mask_ratio > 0 and self.training:              # token masking as regularization
            keep = torch.rand(t.shape[:2], device=t.device) >= mask_ratio
            t = t * keep.unsqueeze(-1).to(t.dtype)
        hiddens = []
        use_ckpt = self.grad_checkpointing and self.training and torch.is_grad_enabled()
        for blk in self.layers:
            if use_ckpt:
                t = torch.utils.checkpoint.checkpoint(blk, t, use_reentrant=False)
            else:
                t = blk(t)
            if return_hidden:
                hiddens.append(t)
        t = self.norm_f(t)
        if restore:
            t = t.index_select(1, inv)
        return (t, hiddens) if return_hidden else t


def ho_vmamba_base(**kw):
    return HOVMamba(embed_dim=768, depth=12, **kw)


def ho_vmamba_large(**kw):
    return HOVMamba(embed_dim=1024, depth=24, **kw)

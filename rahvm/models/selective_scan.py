"""Selective-scan (S6) kernels.

Order of preference at import time:
  1. mamba_ssm CUDA kernel   (fastest; Linux-only in practice)
  2. pure-PyTorch chunked parallel scan  (default fallback, ~log-depth per chunk)
  3. pure-PyTorch sequential reference   (exact, slow; used to validate 2)

The pure-torch paths are numerically equivalent to VMamba's `selective_scan_torch`
(VMamba/classification/models/csms6s.py) and let the whole pipeline run on Windows,
where causal-conv1d / mamba-ssm cannot be built.
"""
import torch
import torch.nn.functional as F

HAS_MAMBA_SSM = False
try:  # pragma: no cover - environment dependent
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _cuda_selective_scan
    HAS_MAMBA_SSM = True
except Exception:
    _cuda_selective_scan = None

HAS_CAUSAL_CONV1D = False
try:  # pragma: no cover - environment dependent
    from causal_conv1d import causal_conv1d_fn as _causal_conv1d_fn
    HAS_CAUSAL_CONV1D = True
except Exception:
    _causal_conv1d_fn = None


def causal_depthwise_conv1d(x, weight, bias=None, activation="silu"):
    """x: (B, D, L) -> (B, D, L). Causal depthwise conv; CUDA kernel when available."""
    if HAS_CAUSAL_CONV1D and x.is_cuda:
        return _causal_conv1d_fn(x, weight.squeeze(1), bias, activation=activation)
    # int() matters under torch.jit tracing (fvcore FLOP counting, export): a traced
    # weight.shape[-1] is a Tensor, which makes padding resolve to [] and conv1d fail.
    k = int(weight.shape[-1])
    L = int(x.shape[-1])
    y = F.conv1d(x, weight, bias, padding=k - 1, groups=int(x.shape[1]))[..., :L]
    return F.silu(y) if activation == "silu" else y


# --------------------------------------------------------------------------------------
# reference: sequential recurrence (exact)
# --------------------------------------------------------------------------------------
def selective_scan_ref(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True):
    """u,delta:(b,d,l)  A:(d,n)  B,C:(b,n,l)  D:(d,)  -> (b,d,l)"""
    dtype_in = u.dtype
    u, delta, A, B, C = u.float(), delta.float(), A.float(), B.float(), C.float()
    if delta_bias is not None:
        delta = delta + delta_bias.float()[..., None]
    if delta_softplus:
        delta = F.softplus(delta)

    b, d, l = u.shape
    n = A.shape[1]
    deltaA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    deltaB_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)

    x = A.new_zeros((b, d, n))
    ys = []
    for i in range(l):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        ys.append(torch.einsum("bdn,bn->bd", x, C[:, :, i]))
    y = torch.stack(ys, dim=2)
    if D is not None:
        y = y + u * D.float().unsqueeze(-1)
    return y.to(dtype_in)


# --------------------------------------------------------------------------------------
# chunked parallel scan (default CPU/Windows path)
# --------------------------------------------------------------------------------------
def selective_scan_chunked(u, delta, A, B, C, D=None, delta_bias=None,
                           delta_softplus=True, chunk: int = 16):
    """Same contract as selective_scan_ref, with L/chunk sequential steps instead of L.

    Within a chunk the recurrence x_i = exp(dA_i) x_{i-1} + dBu_i is solved in closed form
    as

        x_i = sum_{j<=i} exp(cum_i - cum_j) dBu_j  +  exp(cum_i) x_{-1},
        cum_i = sum_{k<=i} dA_k.

    Because A < 0, cum is non-increasing, so every exponent cum_i - cum_j (i >= j) is <= 0
    and each exp() is bounded by 1. The earlier `cumsum(dBu * exp(-cum)) * exp(cum)`
    factorisation is algebraically identical but overflows in fp32: with trained weights
    cum reaches about -110 over 32 steps, so exp(-cum) becomes inf. Hence the pairwise form.

    Cost: chunk x more FLOPs than the sequential scan but chunk x fewer kernel launches,
    with one (b, d, chunk, chunk, n) tensor live at a time.
    """
    dtype_in = u.dtype
    u, delta, A, B, C = u.float(), delta.float(), A.float(), B.float(), C.float()
    if delta_bias is not None:
        delta = delta + delta_bias.float()[..., None]
    if delta_softplus:
        delta = F.softplus(delta)

    b, d, l = u.shape
    n = A.shape[1]
    pad = (chunk - l % chunk) % chunk
    if pad:
        delta = F.pad(delta, (0, pad))
        u = F.pad(u, (0, pad))
        B = F.pad(B, (0, pad))
        C = F.pad(C, (0, pad))
    L = l + pad
    nc = L // chunk

    dA = torch.einsum("bdl,dn->bdln", delta, A).view(b, d, nc, chunk, n)
    dBu = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u).view(b, d, nc, chunk, n)
    Cc = C.view(b, n, nc, chunk)
    cum = dA.cumsum(dim=3)                                   # (b,d,nc,chunk,n), non-increasing
    tri = torch.ones(chunk, chunk, device=u.device, dtype=torch.bool).tril()   # j <= i

    state = u.new_zeros(b, d, n)
    outs = []
    for ci in range(nc):
        c = cum[:, :, ci]                                    # (b,d,chunk,n)
        # exponent[i, j] = cum_i - cum_j, <= 0 on the j <= i triangle we keep.
        # The discarded j > i half has exponent > 0 and overflows to inf, so it must be
        # masked *before* exp() -- masking afterwards would leave inf * 0 = NaN.
        expo = c.unsqueeze(3) - c.unsqueeze(2)               # (b,d,chunk_i,chunk_j,n)
        expo = expo.masked_fill(~tri.view(1, 1, chunk, chunk, 1), float("-inf"))
        decay = torch.exp(expo)
        x = torch.einsum("bdijn,bdjn->bdin", decay, dBu[:, :, ci])
        x = x + torch.exp(c) * state.unsqueeze(2)            # carry-in from previous chunks
        outs.append(torch.einsum("bdcn,bnc->bdc", x, Cc[:, :, ci]))
        state = x[:, :, -1]
    y = torch.cat(outs, dim=2)[..., :l]
    if D is not None:
        y = y + u[..., :l] * D.float().unsqueeze(-1)
    return y.to(dtype_in)


def selective_scan(u, delta, A, B, C, D=None, delta_bias=None,
                   delta_softplus=True, backend="auto"):
    """backend: auto | cuda | chunked | ref"""
    if backend == "auto":
        backend = "cuda" if (HAS_MAMBA_SSM and u.is_cuda) else "chunked"
    if backend == "cuda":
        return _cuda_selective_scan(u, delta, A, B, C, D, z=None,
                                    delta_bias=delta_bias, delta_softplus=delta_softplus)
    if backend == "chunked":
        return selective_scan_chunked(u, delta, A, B, C, D, delta_bias, delta_softplus)
    if backend == "ref":
        return selective_scan_ref(u, delta, A, B, C, D, delta_bias, delta_softplus)
    raise ValueError(backend)

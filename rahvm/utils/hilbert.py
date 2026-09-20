"""Generalized Hilbert (gilbert) ordering for arbitrary W x H patch grids.

Paper Sec. 2.1.1: "As a standard Hilbert curve requires a 2^k x 2^k grid, we use a
generalized Hilbert (gilbert) curve to order all patches without padding, giving the
sequence T_H = {t_pi_H(1), ..., t_pi_H(N)}."

gilbert2d is vendored from https://github.com/jakubcerveny/gilbert
(BSD-2-Clause, (c) 2018 Jakub Cerveny) so the package has no path dependency on the
clone. Kept byte-identical in logic to gilbert/gilbert2d.py.
"""
from functools import lru_cache
from typing import Tuple

import torch


# --------------------------------------------------------------------------------------
# vendored gilbert2d
# --------------------------------------------------------------------------------------
def gilbert2d(width, height):
    """Generalized Hilbert space-filling curve over a (width x height) rectangle."""
    if width >= height:
        yield from _generate2d(0, 0, width, 0, 0, height)
    else:
        yield from _generate2d(0, 0, 0, height, width, 0)


def _sgn(x):
    return -1 if x < 0 else (1 if x > 0 else 0)


def _generate2d(x, y, ax, ay, bx, by):
    w = abs(ax + ay)
    h = abs(bx + by)
    (dax, day) = (_sgn(ax), _sgn(ay))  # unit major direction
    (dbx, dby) = (_sgn(bx), _sgn(by))  # unit orthogonal direction

    if h == 1:  # trivial row fill
        for _ in range(0, w):
            yield (x, y)
            (x, y) = (x + dax, y + day)
        return

    if w == 1:  # trivial column fill
        for _ in range(0, h):
            yield (x, y)
            (x, y) = (x + dbx, y + dby)
        return

    (ax2, ay2) = (ax // 2, ay // 2)
    (bx2, by2) = (bx // 2, by // 2)
    w2 = abs(ax2 + ay2)
    h2 = abs(bx2 + by2)

    if 2 * w > 3 * h:
        if (w2 % 2) and (w > 2):  # prefer even steps
            (ax2, ay2) = (ax2 + dax, ay2 + day)
        yield from _generate2d(x, y, ax2, ay2, bx, by)
        yield from _generate2d(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by)
    else:
        if (h2 % 2) and (h > 2):  # prefer even steps
            (bx2, by2) = (bx2 + dbx, by2 + dby)
        yield from _generate2d(x, y, bx2, by2, ax2, ay2)
        yield from _generate2d(x + bx2, y + by2, ax, ay, bx - bx2, by - by2)
        yield from _generate2d(
            x + (ax - dax) + (bx2 - dbx), y + (ay - day) + (by2 - dby),
            -bx2, -by2, -(ax - ax2), -(ay - ay2),
        )


# --------------------------------------------------------------------------------------
# orderings
# --------------------------------------------------------------------------------------
def _raster(w, h):
    return [(x, y) for y in range(h) for x in range(w)]


def _zorder(w, h):
    """Morton order; interleave bits of (x, y), sorted ascending."""
    def key(p):
        x, y = p
        z = 0
        for i in range(16):
            z |= ((x >> i) & 1) << (2 * i)
            z |= ((y >> i) & 1) << (2 * i + 1)
        return z
    return sorted(_raster(w, h), key=key)


@lru_cache(maxsize=32)
def _perm(order: str, h: int, w: int, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (perm, inv) index tensors of length h*w over row-major patch indices."""
    if order == "hilbert":
        coords = list(gilbert2d(w, h))
    elif order == "raster":
        coords = _raster(w, h)
    elif order == "zorder":
        coords = _zorder(w, h)
    elif order == "random":
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(h * w, generator=g)
        inv = torch.empty_like(idx)
        inv[idx] = torch.arange(h * w)
        return idx, inv
    else:
        raise ValueError(f"unknown patch order '{order}'")

    assert len(coords) == h * w and len(set(coords)) == h * w, \
        f"{order} curve did not cover the {h}x{w} grid exactly (got {len(coords)} pts)"
    perm = torch.tensor([y * w + x for (x, y) in coords], dtype=torch.long)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(h * w, dtype=torch.long)
    return perm, inv


def order_index(order: str, h: int, w: int, device=None, seed: int = 0):
    """perm: sequence position -> row-major patch index.  inv: the inverse map."""
    perm, inv = _perm(order, int(h), int(w), int(seed))
    if device is not None:
        perm, inv = perm.to(device), inv.to(device)
    return perm, inv


def reorder_tokens(x: torch.Tensor, order: str = "hilbert", h: int = None, w: int = None):
    """(B, H*W, C) row-major tokens -> (B, H*W, C) in `order`, plus the inverse index."""
    B, L, C = x.shape
    if h is None or w is None:
        s = int(round(L ** 0.5))
        assert s * s == L, "non-square grid needs explicit h, w"
        h = w = s
    perm, inv = order_index(order, h, w, device=x.device)
    return x.index_select(1, perm), inv


def restore_tokens(x: torch.Tensor, inv: torch.Tensor):
    """Undo reorder_tokens: sequence order -> row-major order."""
    return x.index_select(1, inv)

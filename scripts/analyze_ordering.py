"""Training-free locality analysis of patch orderings (supports Sec. 2.1.1 / Table 4).

A 2-epoch ablation on a few hundred studies is noisy; these statistics are deterministic
properties of the curve, so they hold regardless of dataset, seed or training budget. They
answer "why Hilbert rather than raster or Z-order?" without resting on a single BLEU number.

Which metric is the right one
-----------------------------
Two directions can be measured, and they disagree, so it matters which one the architecture
actually depends on.

  (a) patch -> sequence.  Given two spatially adjacent patches, how far apart are they in
      the sequence?  **Raster wins this**, and by a wide margin on the worst case: every
      vertical neighbour is exactly one grid width apart, so raster's worst case is W while
      Hilbert's is much larger. Do not cite mean/worst neighbour distance for Hilbert.

  (b) sequence -> patch.  Given a contiguous window of the sequence -- which is exactly what
      a unidirectional SSM's recent state summarises -- what 2D region does it cover?
      **Hilbert wins this decisively.** Under Hilbert a window of L tokens is a compact blob
      with diameter ~sqrt(L). Under raster it is a one-row strip whose diameter is the full
      grid width, no matter how small L is.

RA-HVM's scan is unidirectional with finite state, so (b) is the property that governs
whether a localized finding stays inside a short stretch of state. That is the defensible
argument for Hilbert ordering, and it is what this script reports first.

    python scripts/analyze_ordering.py --grid 14
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.utils.hilbert import order_index          # noqa: E402

ORDERS = ["hilbert", "zorder", "raster", "random"]


def _coords(order, g, seed=0):
    perm, _ = order_index(order, g, g, seed=seed)
    return [(int(v) % g, int(v) // g) for v in perm.tolist()], perm


def window_footprint(order, g, L, seed=0):
    """(b) sequence -> patch: mean bbox area and diameter of every L-token window."""
    c, _ = _coords(order, g, seed)
    areas, diams = [], []
    for i in range(len(c) - L + 1):
        w = c[i:i + L]
        xs = [p[0] for p in w]
        ys = [p[1] for p in w]
        bw, bh = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
        areas.append(bw * bh)
        diams.append(max(bw, bh))
    return sum(areas) / len(areas), sum(diams) / len(diams)


def neighbour_stats(order, g, seed=0):
    """(a) patch -> sequence: step distance and 4-neighbour separation."""
    c, perm = _coords(order, g, seed)
    pos = {p: s for s, p in enumerate(perm.tolist())}
    step = sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(c, c[1:])) / (len(c) - 1)
    gaps = []
    for y in range(g):
        for x in range(g):
            for dx, dy in ((1, 0), (0, 1)):
                nx, ny = x + dx, y + dy
                if nx < g and ny < g:
                    gaps.append(abs(pos[y * g + x] - pos[ny * g + nx]))
    return {"step": step, "mean_gap": sum(gaps) / len(gaps), "worst_gap": max(gaps),
            "within_1": sum(1 for d in gaps if d <= 1) / len(gaps)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=14, help="patch grid side (14 for 224/16)")
    ap.add_argument("--windows", type=int, nargs="*", default=[4, 16, 49])
    a = ap.parse_args()
    g = a.grid

    print(f"Patch-ordering locality, {g}x{g} grid ({g * g} tokens)\n")
    print("(b) sequence -> patch : 2D footprint of a contiguous L-token window")
    print("    the property a unidirectional scan actually depends on; lower is better\n")
    hdr = f"{'order':<10}" + "".join(f"{'L=' + str(L) + ' area':>12}{'diam':>7}"
                                     for L in a.windows)
    print(hdr)
    print("-" * len(hdr))
    foot = {}
    for o in ORDERS:
        foot[o] = [window_footprint(o, g, L) for L in a.windows]
        print(f"{o:<10}" + "".join(f"{ar:>12.1f}{di:>7.1f}" for ar, di in foot[o]))

    print("\n(a) patch -> sequence : separation of spatially adjacent patches")
    print("    reported for completeness -- these FAVOUR RASTER, do not cite them for Hilbert\n")
    print(f"{'order':<10}{'step':>8}{'mean gap':>10}{'worst gap':>11}{'<=1':>8}")
    print("-" * 47)
    ns = {}
    for o in ORDERS:
        ns[o] = neighbour_stats(o, g)
        print(f"{o:<10}{ns[o]['step']:>8.3f}{ns[o]['mean_gap']:>10.2f}"
              f"{ns[o]['worst_gap']:>11d}{ns[o]['within_1']:>8.1%}")

    mid = len(a.windows) // 2
    L = a.windows[mid]
    hA, hD = foot["hilbert"][mid]
    rA, rD = foot["raster"][mid]
    zA, zD = foot["zorder"][mid]
    print(f"\nSummary for L={L}:")
    print(f"  Hilbert keeps a {L}-token window inside a {hA:.1f}-patch box of diameter "
          f"{hD:.1f}.")
    print(f"  Raster spreads the same window over {rA:.1f} patches, diameter {rD:.1f} "
          f"({rD / hD:.1f}x wider) -- a one-row strip across the whole image.")
    print(f"  Z-order: area {zA:.1f}, diameter {zD:.1f} ({zD / hD:.1f}x wider); better than")
    print(f"  raster but it still makes long jumps between quadrants.")
    print(f"  Hilbert is also the only curve with step distance 1.000 "
          f"(every consecutive pair is a 4-neighbour).")
    print("\n  Caveat to state plainly: raster has the smaller *pairwise* neighbour gap")
    print(f"  ({ns['raster']['mean_gap']:.2f} vs {ns['hilbert']['mean_gap']:.2f}) and a far "
          f"smaller worst case ({ns['raster']['worst_gap']} vs {ns['hilbert']['worst_gap']}).")
    print("  The Hilbert argument rests on (b), not (a).")


if __name__ == "__main__":
    main()

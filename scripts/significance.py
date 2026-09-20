"""Bootstrap confidence intervals and paired significance tests for report-generation metrics.

Addresses the reviewer request for confidence intervals and significance testing: corpus-level
NLG metrics on a few hundred studies carry more sampling error than single-decimal tables
suggest, and two systems differing by ~0.01 BLEU-4 are often indistinguishable.

Two modes:

  single system   resample studies with replacement, recompute every metric per resample,
                  and report the 2.5/97.5 percentiles as a 95% CI.

  two systems     paired bootstrap on the *same* resampled study indices, giving a CI on the
                  difference and a two-sided p-value for H0: no difference. Pairing matters --
                  both systems see the same studies, so the paired test is far more powerful
                  than comparing two independent CIs.

Inputs are the prediction JSON files written by `evaluate.py`
({"samples": [{"id", "gt", "pred"}, ...]}).

    python scripts/significance.py --pred A.json
    python scripts/significance.py --pred A.json --compare B.json --iters 1000
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.utils.metrics import compute_nlg_scores          # noqa: E402

METRICS = ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4", "ROUGE_L", "CIDEr"]


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    s = d["samples"] if isinstance(d, dict) and "samples" in d else d
    return [(x["gt"], x["pred"]) for x in s]


def load_ids(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    s = d["samples"] if isinstance(d, dict) and "samples" in d else d
    ids = [x.get("id") for x in s]
    return ids if all(i is not None for i in ids) and len(set(ids)) == len(ids) else None


NORMALIZE = False


def score(pairs):
    gts = [g for g, _ in pairs]
    res = [p for _, p in pairs]
    return compute_nlg_scores(gts, res, meteor=False,         # METEOR forks a JVM per call
                              normalize=NORMALIZE)


def pct(xs, q):
    xs = sorted(xs)
    i = min(max(int(q * len(xs)), 0), len(xs) - 1)
    return xs[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--compare", help="a second predictions file for a paired test")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--normalize", action="store_true", help="R2Gen-style text normalisation")
    ap.add_argument("--out", default="checkpoints/runs/significance.json")
    a = ap.parse_args()
    global NORMALIZE
    NORMALIZE = a.normalize

    A = load(a.pred)
    B = load(a.compare) if a.compare else None
    if B is not None:
        # align the two systems by study id; both must be scored against the same reference
        ia, ib = load_ids(a.pred), load_ids(a.compare)
        if ia and ib:
            common = sorted(set(ia) & set(ib))
            ma, mb = dict(zip(ia, A)), dict(zip(ib, B))
            A = [ma[k] for k in common]
            B = [(ma[k][0], mb[k][1]) for k in common]      # system A's reference for both
            print(f"paired on {len(common)} common study ids")
    if B is not None and len(A) != len(B):
        raise SystemExit(f"paired test needs equal lengths, got {len(A)} and {len(B)}")

    base_a = score(A)
    base_b = score(B) if B else None
    n = len(A)
    rng = random.Random(a.seed)
    print(f"n = {n} studies, {a.iters} bootstrap resamples\n")

    boot_a = {m: [] for m in METRICS}
    boot_d = {m: [] for m in METRICS}
    for _ in range(a.iters):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = score([A[i] for i in idx])
        sb = score([B[i] for i in idx]) if B else None
        for m in METRICS:
            boot_a[m].append(sa.get(m, float("nan")))
            if sb is not None:
                boot_d[m].append(sa.get(m, 0.0) - sb.get(m, 0.0))

    report = {"n": n, "iters": a.iters, "system_a": {}, "comparison": {}}
    print(f"{'metric':<10}{'value':>9}{'95% CI':>22}{'width':>9}")
    print("-" * 50)
    for m in METRICS:
        lo, hi = pct(boot_a[m], 0.025), pct(boot_a[m], 0.975)
        report["system_a"][m] = {"value": base_a.get(m), "ci": [lo, hi]}
        print(f"{m:<10}{base_a.get(m, 0):>9.4f}   [{lo:>7.4f}, {hi:>7.4f}]{hi - lo:>9.4f}")

    if B:
        print(f"\nPaired comparison: {os.path.basename(a.pred)} - "
              f"{os.path.basename(a.compare)}\n")
        print(f"{'metric':<10}{'delta':>9}{'95% CI':>22}{'p':>9}  verdict")
        print("-" * 62)
        for m in METRICS:
            d = base_a.get(m, 0.0) - base_b.get(m, 0.0)
            lo, hi = pct(boot_d[m], 0.025), pct(boot_d[m], 0.975)
            # two-sided p: fraction of resamples on the opposite side of 0, doubled
            neg = sum(1 for x in boot_d[m] if x <= 0) / len(boot_d[m])
            p = 2 * min(neg, 1 - neg)
            sig = "significant" if (lo > 0 or hi < 0) else "not significant"
            report["comparison"][m] = {"delta": d, "ci": [lo, hi], "p": p, "significant": lo > 0 or hi < 0}
            print(f"{m:<10}{d:>+9.4f}   [{lo:>+7.4f}, {hi:>+7.4f}]{p:>9.3f}  {sig}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nreport -> {a.out}")


if __name__ == "__main__":
    main()

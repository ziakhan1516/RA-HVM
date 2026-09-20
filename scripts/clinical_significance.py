"""Bootstrap CIs and paired tests for the clinical metrics (CheXbert P/R/F1, RadGraph-F1).

`significance.py` covers the n-gram metrics. The clinical scorers are expensive, so here each
report is labelled / scored once and the bootstrap resamples the per-study results:

  * CheXbert: 14-label vectors for reference and prediction -> micro P/R/F1 (all 14 and the
    5-finding subset) recomputed on every resample. Precision vs recall separates
    false-positive findings from omissions (reviewer rK23, S1).
  * RadGraph: per-study partial-reward F1, averaged.

Runs in the metrics environment (radgraph / f1chexbert need transformers 4.x):

    envs/metrics/bin/python scripts/clinical_significance.py --pred A.json [--compare B.json]
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.utils.metrics import _tokenizer_compat           # noqa: E402


def load(path):
    s = json.load(open(path, encoding="utf-8"))["samples"]
    return {x["id"]: (x["gt"], x["pred"]) for x in s}


def micro(G, P):
    tp = (G & P).sum()
    p = tp / max(P.sum(), 1)
    r = tp / max(G.sum(), 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--compare")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--out")
    a = ap.parse_args()
    _tokenizer_compat()
    from f1chexbert import F1CheXbert
    from radgraph import F1RadGraph

    A = load(a.pred)
    B = load(a.compare) if a.compare else None
    ids = sorted(set(A) & set(B)) if B else sorted(A)
    gts = [A[i][0] for i in ids]                        # system A's reference for both
    systems = {"A": [A[i][1] for i in ids]}
    if B:
        systems["B"] = [B[i][1] for i in ids]

    cx = F1CheXbert()
    i5 = cx.target_names_5_index
    G = np.array([cx.get_label(t) for t in gts]).astype(bool)
    rg = F1RadGraph(reward_level="partial")
    lab, rad = {}, {}
    for k, preds in systems.items():
        lab[k] = np.array([cx.get_label(t) for t in preds]).astype(bool)
        _, per, _, _ = rg(hyps=preds, refs=gts)
        rad[k] = np.asarray(per, dtype=np.float64)

    def metrics(idx, k):
        g, p = G[idx], lab[k][idx]
        P14, R14, F14 = micro(g, p)
        P5, R5, F5 = micro(g[:, i5], p[:, i5])
        return {"CheXbert14_micro_P": P14, "CheXbert14_micro_R": R14, "CheXbert14_micro_F1": F14,
                "CheXbert5_micro_P": P5, "CheXbert5_micro_R": R5, "CheXbert5_micro_F1": F5,
                "RadGraph_F1": rad[k][idx].mean()}

    n = len(ids)
    rng = np.random.default_rng(0)
    full = np.arange(n)
    res = {"n": n, "systems": {}}
    boots = {k: [] for k in systems}
    for _ in range(a.iters):
        idx = rng.integers(0, n, n)
        for k in systems:
            boots[k].append(metrics(idx, k))
    names = list(metrics(full, "A"))
    for k in systems:
        base = metrics(full, k)
        res["systems"][k] = {m: {"value": float(base[m]),
                                 "ci95": [float(np.percentile([b[m] for b in boots[k]], 2.5)),
                                          float(np.percentile([b[m] for b in boots[k]], 97.5))]}
                             for m in names}
    print(f"n = {n} studies, {a.iters} bootstrap resamples")
    for k in systems:
        print(f"\nsystem {k}: {a.pred if k == 'A' else a.compare}")
        for m in names:
            v = res["systems"][k][m]
            print(f"  {m:<22} {v['value']:.4f}  [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]")
    if B:
        res["paired_A_minus_B"] = {}
        print("\npaired difference A - B")
        for m in names:
            d = np.array([x[m] - y[m] for x, y in zip(boots["A"], boots["B"])])
            delta = float(metrics(full, "A")[m] - metrics(full, "B")[m])
            p = float(2 * min((d <= 0).mean(), (d >= 0).mean()))
            ci = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
            res["paired_A_minus_B"][m] = {"delta": delta, "ci95": ci, "p": min(p, 1.0)}
            print(f"  {m:<22} {delta:+.4f}  [{ci[0]:+.4f}, {ci[1]:+.4f}]  p={min(p, 1.0):.4f}")
    out = a.out or os.path.splitext(a.pred)[0] + "_clinical_sig.json"
    json.dump(res, open(out, "w"), indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

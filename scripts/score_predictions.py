"""Score a saved predictions file with every metric of Sec. 3.3 plus disease-label P/R/F1.

Decoupled from generation so the clinical scorers can run in their own environment: radgraph
and f1chexbert still need transformers 4.x, while training runs on transformers 5.

    envs/metrics/bin/python scripts/score_predictions.py --pred run/test_predictions.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.utils.metrics import compute_all, compute_nlg_scores, format_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--extras", nargs="*",
                    default=["bertscore", "radgraph", "ratescore", "chexbert"])
    ap.add_argument("--out")
    a = ap.parse_args()

    d = json.load(open(a.pred, encoding="utf-8"))
    gts = [s["gt"] for s in d["samples"]]
    res = [s["pred"] for s in d["samples"]]
    scores = compute_all(gts, res, extras=a.extras)
    scores["n"] = len(res)
    scores["unique_preds"] = len(set(res))
    scores["distinct_ratio"] = len(set(res)) / max(len(res), 1)
    # same n-gram metrics after R2Gen-style normalisation (comparable with published baselines)
    for k, v in compute_nlg_scores(gts, res, normalize=True).items():
        scores[f"norm_{k}"] = v
    print(format_scores(scores, f"{a.pred} (n={len(res)})"))
    for k in sorted(scores):
        if k.startswith(("CheXbert", "norm_")):
            print(f"  {k:<22} {scores[k]:.4f}")
    out = a.out or os.path.splitext(a.pred)[0] + "_scores.json"
    json.dump(scores, open(out, "w"), indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

"""Per-disease, normal/abnormal and repetition analysis of saved test predictions (added 2026-11-16).

Reads test_predictions.json files written by scripts/evaluate.py and reports, with CheXbert labels:
  * per-label support, predicted positives, TP / FP / FN, precision, recall and F1 (14 labels);
  * the same counts split into studies whose reference is labelled "No Finding" (normal) and the rest;
  * RadGraph-F1 for the normal and abnormal groups;
  * the number of distinct generated reports and the share of the most frequent one;
  * examples of abnormal studies for which the generated report is labelled "No Finding".

    envs/metrics/bin/python scripts/per_disease_report.py --pred A.json --compare B.json \
        --names RA-HVM R2Gen --out results/per_disease_iu_xray.json
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rahvm.utils.metrics import _tokenizer_compat           # noqa: E402


def load(path):
    s = json.load(open(path, encoding="utf-8"))["samples"]
    return {x["id"]: (x["gt"], x["pred"]) for x in s}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--compare")
    ap.add_argument("--names", nargs="*", default=["A", "B"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    _tokenizer_compat()
    from f1chexbert import F1CheXbert
    from radgraph import F1RadGraph

    A = load(a.pred)
    B = load(a.compare) if a.compare else None
    ids = sorted(set(A) & set(B)) if B else sorted(A)
    gts = [A[i][0] for i in ids]
    systems = {a.names[0]: [A[i][1] for i in ids]}
    if B:
        systems[a.names[1]] = [B[i][1] for i in ids]

    cx = F1CheXbert()
    names = list(cx.target_names)
    nf = names.index("No Finding")
    G = np.array([cx.get_label(t) for t in gts]).astype(bool)
    normal = G[:, nf]
    path = [j for j in range(len(names)) if j != nf]          # the 13 finding labels
    rg = F1RadGraph(reward_level="partial")

    res = {"n": len(ids), "labels": names, "n_normal": int(normal.sum()), "n_abnormal": int((~normal).sum()),
           "reference_positives": {names[j]: int(G[:, j].sum()) for j in range(len(names))}, "systems": {}}
    for k, preds in systems.items():
        P = np.array([cx.get_label(t) for t in preds]).astype(bool)
        _, per, _, _ = rg(hyps=preds, refs=gts)
        per = np.asarray(per, dtype=np.float64)
        out = {"per_label": {}, "groups": {}}
        for j, nm in enumerate(names):
            tp = int((G[:, j] & P[:, j]).sum()); fp = int((~G[:, j] & P[:, j]).sum()); fn = int((G[:, j] & ~P[:, j]).sum())
            p, r, f = prf(tp, fp, fn)
            out["per_label"][nm] = {"support": int(G[:, j].sum()), "predicted": int(P[:, j].sum()),
                                    "TP": tp, "FP": fp, "FN": fn, "P": p, "R": r, "F1": f}
        for gname, m in (("normal", normal), ("abnormal", ~normal)):
            g, p_ = G[m][:, path], P[m][:, path]
            tp = int((g & p_).sum()); fp = int((~g & p_).sum()); fn = int((g & ~p_).sum())
            pp, rr, ff = prf(tp, fp, fn)
            out["groups"][gname] = {
                "n": int(m.sum()),
                "generated_labelled_no_finding": int(P[m][:, nf].sum()),
                "reference_findings": int(g.sum()), "findings_detected_TP": tp,
                "findings_missed_FN": fn, "findings_false_positive_FP": fp,
                "finding_P": pp, "finding_R": rr, "finding_F1": ff,
                "studies_with_any_reference_finding_detected": int(((g & p_).sum(1) > 0).sum()),
                "RadGraph_F1": float(per[m].mean()),
            }
        cnt = collections.Counter(preds)
        top = cnt.most_common(3)
        out["distinct_reports"] = len(cnt)
        out["most_frequent_report_share"] = top[0][1] / len(preds)
        out["top3_reports"] = [{"count": c, "text": t} for t, c in top]
        miss = [i for i in range(len(ids)) if (~normal)[i] and P[i, nf]]
        out["abnormal_reference_but_generated_no_finding"] = len(miss)
        out["failure_examples"] = [
            {"id": ids[i], "reference": gts[i], "generated": preds[i],
             "reference_labels": [names[j] for j in range(len(names)) if G[i, j]]}
            for i in miss[:60]]
        res["systems"][k] = out

    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("n", res["n"], "normal", res["n_normal"], "abnormal", res["n_abnormal"])
    for k, o in res["systems"].items():
        print(f"\n== {k}: distinct {o['distinct_reports']}, top report share {o['most_frequent_report_share']:.3f}")
        print(f"{'label':<28}{'supp':>5}{'pred':>6}{'TP':>5}{'FP':>5}{'FN':>5}{'P':>7}{'R':>7}{'F1':>7}")
        for nm, v in o["per_label"].items():
            print(f"{nm:<28}{v['support']:>5}{v['predicted']:>6}{v['TP']:>5}{v['FP']:>5}{v['FN']:>5}{v['P']:>7.3f}{v['R']:>7.3f}{v['F1']:>7.3f}")
        for gname, v in o["groups"].items():
            print(gname, json.dumps(v))
        print("abnormal reference but generated 'No Finding':", o["abnormal_reference_but_generated_no_finding"])


if __name__ == "__main__":
    main()

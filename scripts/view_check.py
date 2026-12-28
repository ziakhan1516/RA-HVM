"""Compare RA-HVM (configuration A) and R2Gen by the view of the first image of each IU X-Ray test study.

RA-HVM received the first listed image, which is a lateral view in 57 of the 590 test studies.
Uses only files in results/, so no data or model is needed.

    python scripts/view_check.py
"""
import json
import os

import numpy as np

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def load(p):
    with open(os.path.join(R, p), encoding="utf-8") as f:
        return json.load(f)


def main():
    with open(os.path.join(R, "views/lateral_first_studies.txt")) as f:
        lateral = {x.strip() for x in f if x.strip() and x[0] != "#"}
    a, b = load("views/radgraph_config_A.json"), load("views/radgraph_r2gen.json")
    lab = load("views/chexbert_labels.json")
    pred = load("predictions/config_A.json")
    ids = sorted(a)
    print(f"{len(ids)} test studies, {len(lateral)} with a lateral view first ({100 * len(lateral) / len(ids):.1f}%)")
    groups = {"all": ids, "frontal first": [i for i in ids if i not in lateral],
              "lateral first": [i for i in ids if i in lateral]}
    for name, sel in groups.items():
        x, y = np.array([a[i] for i in sel]), np.array([b[i] for i in sel])
        d = (x - y)[np.random.default_rng(0).integers(0, len(sel), (2000, len(sel)))].mean(1)
        p = min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f"{name:<14} n={len(sel):<4} RadGraph-F1 {x.mean():.3f} vs {y.mean():.3f}  difference "
              f"{x.mean() - y.mean():.3f} [{lo:.3f}, {hi:.3f}]  p {'< 0.001' if p < 0.001 else f'= {p:.3f}'}")
    repeated = [i for i in ids if pred[i].count("low lung volumes with bronchovascular crowding") > 1]
    print(f"repeated sentence: {len(repeated)} studies, {sum(i in lateral for i in repeated)} with a lateral input")
    k13 = [k for k, n in enumerate(lab["names"]) if n != "No Finding"]
    hit = [(i, lab["names"][k]) for i in ids for k in k13
           if lab["studies"][i]["reference"][k] == 1 and lab["studies"][i]["config_A"][k] == 1]
    print("findings detected by RA-HVM:", hit)


if __name__ == "__main__":
    main()

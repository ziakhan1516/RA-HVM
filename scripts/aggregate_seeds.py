"""Mean, standard deviation and Welch t-test over the three seeds of the controlled runs.

    python scripts/aggregate_seeds.py                        # from results/run_summary.json
    python scripts/aggregate_seeds.py --runs checkpoints/runs   # from your own runs (run_seed_replicates.sh)
"""
import argparse
import json
import os
import re

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = (42, 7, 123)
GROUPS = {
    "Patch ordering (configuration B schedule 12+10)": {
        "Hilbert": "ordering/hilbert", "Raster": "ordering/raster"},
    "Regional branch (configuration A schedule 12+10)": {
        "Full model (detector proposals + Region Enhancement)": "variants/full",
        "No regional branch (global only)": "variants/no_regional",
        "No Region Enhancement": "variants/no_region_enhancement",
        "Random boxes": "variants/random_boxes",
        "Lesion-trained detector": "variants/lesion_detector"},
}
METRICS = [("val_loss", "Val. loss"), ("norm_BLEU_4", "B4"), ("norm_CIDEr", "C"),
           ("RadGraph_F1", "RG-F1"), ("CheXbert14_micro_F1", "CX14-F1"), ("unique_preds", "Distinct")]


def load(run, summary, runs_root):
    if runs_root is None:
        r = summary[run]
        return dict(r["scores"], val_loss=r["best_val_loss"])
    d = os.path.join(runs_root, run)
    with open(f"{d}/test_predictions_scores.json") as f:
        s = json.load(f)
    with open(f"{d}/generation.log", errors="replace") as f:
        s["val_loss"] = float(re.findall(r"best val loss ([0-9.]+)", f.read())[-1])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", help="folder with your own runs; default: the published summary")
    ap.add_argument("--out", help="write the result to this JSON file")
    a = ap.parse_args()
    with open(os.path.join(ROOT, "results/run_summary.json")) as f:
        summary = json.load(f)

    out = {}
    for group, rows in GROUPS.items():
        print("\n" + group)
        out[group], vals = {}, {}
        print(f"{'setting':<54}" + "".join(f"{n:>20}" for _, n in METRICS))
        for name, run in rows.items():
            s = [load(f"{run}_seed{k}", summary, a.runs) for k in SEEDS]
            vals[name] = {k: np.array([x[k] for x in s], float) for k, _ in METRICS}
            out[group][name] = {k: {"values": v.tolist(), "mean": float(v.mean()), "sd": float(v.std(ddof=1))}
                                for k, v in vals[name].items()}
            print(f"{name:<54}" + "".join(f"{v.mean():>11.4f} ± {v.std(ddof=1):<6.4f}" for v in vals[name].values()))
        ref = list(rows)[0]
        for name in list(rows)[1:]:
            p = {n: float(stats.ttest_ind(vals[ref][k], vals[name][k], equal_var=False).pvalue) for k, n in METRICS}
            out[group][name]["welch_p_vs_" + ref] = p
            print(f"  Welch t-test, {ref} vs {name}: " + ", ".join(f"{n} P={v:.2f}" for n, v in p.items()))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

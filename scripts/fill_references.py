"""Add the reference reports to the generated reports in results/predictions.

The repository holds only the generated reports, because the reference reports belong to IU X-Ray.
Run scripts/prepare_iu_xray.py first. The output files have the format of scripts/evaluate.py, so they
can be passed to score_predictions.py, significance.py, clinical_significance.py and per_disease_report.py.

    python scripts/fill_references.py                      # all runs -> runs/predictions/
    python scripts/fill_references.py --runs config_A r2gen
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rahvm.data.datasets import clean_report                       # noqa: E402

MAX_WORDS = 60          # reports were limited to 60 words in training and scoring


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-file", default=os.path.join(ROOT, "data/iu_xray_full/test.jsonl"))
    ap.add_argument("--runs", nargs="*", help="run names, e.g. config_A variants/full_seed7")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/predictions"))
    a = ap.parse_args()

    order, refs = [], {}
    with open(a.test_file, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                sid = r["images"][0].split("/")[-2]
                order.append(sid)
                refs[sid] = " ".join(clean_report(r["response"]).split()[:MAX_WORDS])

    src = os.path.join(ROOT, "results/predictions")
    names = a.runs or sorted(os.path.relpath(p, src)[:-5]
                             for p in glob.glob(src + "/**/*.json", recursive=True))
    for name in names:
        with open(os.path.join(src, name + ".json"), encoding="utf-8") as f:
            pred = json.load(f)
        assert set(pred) == set(refs), f"{name}: study ids differ from the test split"
        out = os.path.join(a.out, name + ".json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"samples": [{"id": i, "gt": refs[i], "pred": pred[i]} for i in order]}, f, indent=2)
    print(f"{len(names)} files -> {a.out}")


if __name__ == "__main__":
    main()

"""Reproduce the paper's ablation grids.

Table 2 (architecture) : full / w/o Hilbert ordering / w/o AR pre-training /
                         w/o regional branch / w/o Region Enhancement / w/o Q-Former
Table 4 (orderings)    : hilbert | raster | zorder | random
Table 4 (proposals m)  : 10 | 25 | 50 | 75 | 100
Table 5 (detector)     : detector proposals | random proposals | no regional branch

Each variant is trained and scored with the same config, so the numbers are comparable.

    python scripts/run_ablations.py --config configs/iu_xray_small.yaml --study architecture
"""
import argparse
import copy
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.engine.trainer import evaluate, make_loaders, train_rahvm   # noqa: E402
from rahvm.models.build import build_rahvm, load_config                # noqa: E402

STUDIES = {
    "architecture": [
        ("full model", {}),
        ("w/o Hilbert ordering", {"model.patch_order": "raster"}),
        ("w/o autoregressive pre-training", {"model.backbone_ckpt": None}),
        ("w/o regional branch", {"model.use_regional": False}),
        ("w/o Region Enhancement", {"model.use_region_enhancement": False}),
        ("w/o Q-Former", {"model.use_qformer": False}),
    ],
    "ordering": [(o, {"model.patch_order": o}) for o in
                 ["random", "raster", "zorder", "hilbert"]],
    "proposals": [(f"m={m}", {"model.num_proposals": m}) for m in [10, 25, 50, 75, 100]],
    # Table 5: does it matter *where* the regions are, or just that there are m of them?
    # Table 5 + P3xK's "replace a component with a simpler candidate": does it matter
    # *where* the m regions are, or only that there are m of them?
    "detector": [
        ("Faster R-CNN proposals", {"model.region_source": "detector"}),
        ("saliency-peak proposals", {"model.region_source": "saliency"}),
        ("random proposals", {"model.region_source": "random"}),
        ("no regional branch", {"model.use_regional": False}),
    ],
}


def apply(cfg, overrides):
    cfg = copy.deepcopy(cfg)
    for k, v in overrides.items():
        sec, key = k.split(".", 1)
        cfg[sec][key] = v
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--study", choices=list(STUDIES) + ["all"], default="architecture")
    ap.add_argument("--stage", default="generation")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="checkpoints/runs/ablations.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    base = load_config(a.config)
    device = torch.device(a.device)
    studies = list(STUDIES) if a.study == "all" else [a.study]
    results = {}

    for study in studies:
        results[study] = {}
        for name, ov in STUDIES[study]:
            print(f"\n{'=' * 70}\n[{study}] {name}\n{'=' * 70}", flush=True)
            cfg = apply(base, ov)
            sc = cfg[a.stage]
            if a.epochs:
                sc["epochs"] = a.epochs
            if a.limit:
                cfg["data"]["limit"] = a.limit
            sc["out_dir"] = os.path.join(sc["out_dir"], "abl",
                                         name.replace("/", "").replace(" ", "_"))
            cfg["model"]["num_query_token"] = sc.get("num_query_token", 64)
            try:
                model = build_rahvm(cfg, stage=a.stage).to(device)
                loaders = make_loaders(cfg["data"], sc["batch_size"])
                train_rahvm(model, loaders, sc, device, stage=a.stage)
                scores, _, _ = evaluate(model, loaders["test"], device, sc)
                results[study][name] = {k: round(v, 4) for k, v in scores.items()}
                print({k: round(v, 4) for k, v in scores.items()})
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}")
                results[study][name] = {"error": f"{type(e).__name__}: {e}"}
            finally:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

    # summary table, B4 / M / R-L / C as in the paper
    for study, rows in results.items():
        print(f"\n--- {study} ---")
        print(f"{'variant':<34}{'B4':>8}{'M':>8}{'R-L':>8}{'C':>8}{'uniq':>7}")
        for n, s in rows.items():
            if "error" in s:
                print(f"{n:<34}{'error':>8}")
            else:
                u = s.get("unique_preds", -1)
                flag = "  <-- collapsed" if 0 <= u <= 2 else ""
                print(f"{n:<34}{s.get('BLEU_4', 0):>8.3f}{s.get('METEOR', 0):>8.3f}"
                      f"{s.get('ROUGE_L', 0):>8.3f}{s.get('CIDEr', 0):>8.3f}"
                      f"{u:>7d}{flag}")
        if any(0 <= r.get("unique_preds", -1) <= 2 for r in rows.values()):
            print("  NOTE: collapsed variants emit one constant sentence, so their NLG")
            print("  scores compare which sentence was picked, not component contribution.")
    print(f"\nresults -> {a.out}")


if __name__ == "__main__":
    main()

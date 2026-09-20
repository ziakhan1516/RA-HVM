"""Check every ablation checkpoint for mode collapse before trusting its NLG scores.

An undertrained captioner tends to emit one constant sentence for every image. BLEU, ROUGE
and CIDEr still return finite, plausible-looking values in that state, so a metric table
alone cannot tell you whether a variant learned anything. Worse, two structurally different
variants that both collapse onto the same sentence score bit-identically, which reads as a
suspicious coincidence rather than the artefact it is.

This walks the per-variant checkpoints written by run_ablations.py, regenerates reports, and
reports how many distinct outputs each variant actually produces.

    python scripts/check_collapse.py --config configs/iu_xray_small.yaml
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.engine.trainer import make_loaders                   # noqa: E402
from rahvm.models.build import build_rahvm, load_config         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/iu_xray_small.yaml")
    ap.add_argument("--abl-dir", default="checkpoints/runs/iu_small/generation/abl")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--num-beams", type=int, default=3)
    ap.add_argument("--out", default="checkpoints/runs/collapse_check.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    device = torch.device(a.device)
    base = load_config(a.config)
    gen = base["generation"]
    loaders = make_loaders(base["data"], 4, splits=("test",))
    results = {}

    ckpts = sorted(glob.glob(os.path.join(a.abl_dir, "*", "rahvm_generation_best.pth")))
    if not ckpts:
        print(f"no checkpoints under {a.abl_dir}")
        return
    print(f"checking {len(ckpts)} variants, {a.limit} test studies each\n")
    print(f"{'variant':<34}{'unique':>8}{'distinct':>10}  most common output")
    print("-" * 100)

    for ck in ckpts:
        name = os.path.basename(os.path.dirname(ck))
        cfg = load_config(a.config)
        cfg["model"]["resume"] = ck
        cfg["model"]["num_query_token"] = gen.get("num_query_token", 64)
        # the variant's own switches matter for rebuilding it
        if name.startswith("wo_regional"):
            cfg["model"]["use_regional"] = False
        if name.startswith("wo_Q-Former") or name.startswith("wo_QFormer"):
            cfg["model"]["use_qformer"] = False
        if name.startswith("wo_Region_Enhancement"):
            cfg["model"]["use_region_enhancement"] = False
        if name.startswith("wo_Hilbert"):
            cfg["model"]["patch_order"] = "raster"
        try:
            model = build_rahvm(cfg, stage="generation").to(device).eval()
            preds = []
            with torch.no_grad():
                for batch in loaders["test"]:
                    preds += model.generate(batch["image"].to(device),
                                            max_new_tokens=gen.get("max_new_tokens", 80),
                                            num_beams=a.num_beams)
                    if len(preds) >= a.limit:
                        break
            preds = preds[: a.limit]
            c = Counter(preds)
            top, n_top = c.most_common(1)[0]
            results[name] = {"unique": len(c), "n": len(preds),
                            "distinct_ratio": len(c) / len(preds),
                            "top_share": n_top / len(preds), "top": top}
            print(f"{name:<34}{len(c):>8}{len(c) / len(preds):>9.1%}  "
                  f"{top[:52]!r}")
        except Exception as e:
            print(f"{name:<34}  FAILED {type(e).__name__}: {e}")
            results[name] = {"error": f"{type(e).__name__}: {e}"}
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()

    collapsed = [k for k, v in results.items() if v.get("unique", 99) <= 2]
    print(f"\n{len(collapsed)}/{len(results)} variants collapsed to <=2 distinct outputs.")
    if collapsed:
        print("Their BLEU/ROUGE/CIDEr differences reflect which constant sentence each")
        print("landed on, not component contribution. Do not cite them as ablation evidence.")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nreport -> {a.out}")


if __name__ == "__main__":
    main()

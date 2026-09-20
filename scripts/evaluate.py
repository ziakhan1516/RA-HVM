"""Evaluate a trained RA-HVM checkpoint (paper Sec. 3.3 metrics).

    python scripts/evaluate.py --config configs/iu_xray_small.yaml \
        --ckpt checkpoints/runs/iu_small/generation/rahvm_generation_best.pth \
        --extras bertscore radgraph ratescore
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.engine.trainer import evaluate, make_loaders          # noqa: E402
from rahvm.models.build import build_rahvm, load_config          # noqa: E402
from rahvm.utils.metrics import format_scores                    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-beams", type=int)
    ap.add_argument("--max-new-tokens", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--extras", nargs="*", default=[],
                    choices=["bertscore", "radgraph", "ratescore", "chexbert"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg = load_config(a.config)
    gen = cfg["generation"]
    cfg["model"]["resume"] = a.ckpt
    cfg["model"]["num_query_token"] = gen.get("num_query_token", 64)
    if a.num_beams:
        gen["num_beams"] = a.num_beams
    if a.max_new_tokens:
        gen["max_new_tokens"] = a.max_new_tokens

    device = torch.device(a.device)
    model = build_rahvm(cfg, stage="generation").to(device)
    loaders = make_loaders(cfg["data"], a.batch_size, splits=(a.split,))
    out = a.out or os.path.join(gen["out_dir"], f"{a.split}_predictions.json")

    scores, gts, res = evaluate(model, loaders[a.split], device, gen,
                                extras=a.extras, save_to=out, limit=a.limit)
    print(format_scores(scores, f"{cfg['name']} / {a.split} / n={len(res)}"))
    print(f"\npredictions -> {out}")


if __name__ == "__main__":
    main()

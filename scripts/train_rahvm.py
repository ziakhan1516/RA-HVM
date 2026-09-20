"""Stages 2-3: visual-language alignment and report generation.

Two phases, following Sec. 3.2:

    # representation learning (16 queries, L_ITC + L_ITM + L_ITG)
    python scripts/train_rahvm.py --config configs/iu_xray_small.yaml --stage representation

    # report generation (64 queries, L_ITG, GPT-2 body frozen)
    python scripts/train_rahvm.py --config configs/iu_xray_small.yaml --stage generation \
        --resume checkpoints/runs/iu_small/representation/rahvm_representation_best.pth
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.engine.trainer import evaluate, make_loaders, train_rahvm   # noqa: E402
from rahvm.models.build import build_rahvm, load_config, save_config   # noqa: E402
from rahvm.utils.metrics import format_scores                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=["representation", "generation"], default="generation")
    ap.add_argument("--resume", help="checkpoint to initialize from (e.g. the previous stage)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-regional", action="store_true", help="ablation: drop region branch")
    ap.add_argument("--no-region-enhancement", action="store_true")
    ap.add_argument("--no-qformer", action="store_true")
    ap.add_argument("--patch-order", choices=["hilbert", "raster", "zorder", "random"])
    ap.add_argument("--region-source", choices=["detector", "saliency", "random"])
    ap.add_argument("--num-proposals", type=int)
    ap.add_argument("--backbone-ckpt", help="override model.backbone_ckpt")
    ap.add_argument("--out-dir", help="override the stage's out_dir")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--loss-weights", type=float, nargs=3, metavar=("ITC", "ITM", "ITG"),
                    help="Eq. 12 term weights (sensitivity study; default 1 1 1)")
    ap.add_argument("--eval-after", action="store_true", help="score the test split when done")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    cfg = load_config(a.config)
    sc = cfg[a.stage]
    for k, v in [("epochs", a.epochs), ("batch_size", a.batch_size), ("lr", a.lr)]:
        if v is not None:
            sc[k] = v
    m = cfg["model"]
    m["num_query_token"] = sc.get("num_query_token", m.get("num_query_token", 32))
    if a.resume:
        m["resume"] = a.resume
    if a.limit:
        cfg["data"]["limit"] = a.limit
    if a.patch_order:
        m["patch_order"] = a.patch_order
    if a.no_regional:
        m["use_regional"] = False
    if a.no_region_enhancement:
        m["use_region_enhancement"] = False
    if a.no_qformer:
        m["use_qformer"] = False
    if a.region_source:
        m["region_source"] = a.region_source
    if a.num_proposals:
        m["num_proposals"] = a.num_proposals
    if a.backbone_ckpt:
        m["backbone_ckpt"] = a.backbone_ckpt
    if a.out_dir:
        sc["out_dir"] = a.out_dir
    if a.seed is not None:
        cfg["seed"] = a.seed

    device = torch.device(a.device)
    torch.manual_seed(cfg.get("seed", 42))

    model = build_rahvm(cfg, stage=a.stage).to(device)
    if a.loss_weights:
        model.loss_weights = dict(zip(("loss_itc", "loss_itm", "loss_itg"), a.loss_weights))
        sc["loss_weights"] = list(a.loss_weights)
    loaders = make_loaders(cfg["data"], sc["batch_size"])
    save_config(cfg, os.path.join(sc["out_dir"], "config.yaml"))
    if m.get("feature_standardize") and not float(model.feat_fitted):
        model.fit_feature_stats(loaders["train"], device)

    best = train_rahvm(model, loaders, sc, device, stage=a.stage)
    print(f"[{a.stage}] best val loss {best:.4f}")

    if a.eval_after and model.gpt2 is not None:
        ck = os.path.join(sc["out_dir"], f"rahvm_{a.stage}_best.pth")
        if os.path.isfile(ck):
            model.load_state_dict(torch.load(ck, map_location="cpu",
                                             weights_only=False)["model"], strict=False)
            model.to(device)
        scores, _, _ = evaluate(model, loaders["test"], device, sc,
                                save_to=os.path.join(sc["out_dir"], "test_predictions.json"))
        print(format_scores(scores, f"test ({cfg['name']}, {a.stage})"))


if __name__ == "__main__":
    main()

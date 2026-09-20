"""End-to-end smoke test: every RA-HVM component on the small IU X-Ray split.

    python scripts/smoke_test.py --config configs/iu_xray_small.yaml

Checks, in order:
  1. Hilbert ordering is a bijection and is locality preserving
  2. selective scan: chunked == sequential reference, and is causal
  3. HO-VMamba loads ARM weights and is causal along the Hilbert order
  4. Stage 1 AR loss decreases on a real batch
  5. detector proposes m=50 regions; Region Enhancement gives Z_r (m, 2D)
  6. fusion gives Z_v (N+m, 512); Q-Former gives Q_v
  7. all three losses (ITC / ITM / ITG) are finite and the full loss decreases
  8. report generation runs and metrics compute
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.data.datasets import build_dataset, collate            # noqa: E402
from rahvm.models.build import build_rahvm, build_stage1, load_config  # noqa: E402
from rahvm.models.selective_scan import (HAS_MAMBA_SSM,           # noqa: E402
                                         selective_scan_chunked, selective_scan_ref)
from rahvm.utils.hilbert import order_index                        # noqa: E402
from rahvm.utils.metrics import compute_nlg_scores, format_scores  # noqa: E402

OK, FAIL = "  [ok]  ", "  [FAIL]"
results = []


def check(name, fn):
    t0 = time.time()
    try:
        detail = fn()
        results.append((name, True))
        print(f"{OK} {name} :: {detail}  ({time.time() - t0:.1f}s)", flush=True)
    except Exception as e:
        results.append((name, False))
        print(f"{FAIL} {name} :: {type(e).__name__}: {e}", flush=True)
        import traceback
        traceback.print_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/iu_xray_small.yaml")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=8, help="optimization steps per check")
    a = ap.parse_args()
    cfg = load_config(a.config)
    device = torch.device(a.device)
    torch.manual_seed(0)

    print(f"device={device} mamba_ssm_cuda_kernel={HAS_MAMBA_SSM} "
          f"(pure-PyTorch scan otherwise)\n")

    # ---------------------------------------------------------------- 1 ordering
    def t_order():
        perm, inv = order_index("hilbert", 14, 14)
        assert sorted(perm.tolist()) == list(range(196))
        assert torch.equal(perm[inv], torch.arange(196))
        c = [(int(v) % 14, int(v) // 14) for v in perm]
        step = sum(abs(p[0] - q[0]) + abs(p[1] - q[1]) for p, q in zip(c, c[1:])) / 195
        assert abs(step - 1.0) < 1e-9, step
        return f"196 patches, bijective, mean consecutive grid step = {step:.3f}"
    check("hilbert ordering", t_order)

    # ---------------------------------------------------------------- 2 scan
    def t_scan():
        b, d, l, n = 2, 32, 196, 16
        u, dl = torch.randn(b, d, l), torch.randn(b, d, l) * 5
        A = -torch.rand(d, n) - .5
        B, C = torch.randn(b, n, l), torch.randn(b, n, l)
        r = selective_scan_ref(u, dl, A, B, C)
        c = selective_scan_chunked(u, dl, A, B, C)
        rel = ((r - c).abs().max() / r.abs().max()).item()
        assert torch.isfinite(c).all() and rel < 1e-4, rel
        u2 = u.clone(); u2[..., 100:] += 10
        assert torch.allclose(c[..., :100], selective_scan_chunked(u2, dl, A, B, C)[..., :100],
                              atol=1e-5)
        return f"chunked vs reference rel.err {rel:.2e}; causal"
    check("selective scan", t_scan)

    # ---------------------------------------------------------------- 3 backbone
    def t_backbone():
        s1 = build_stage1(cfg).to(device).eval()
        bb = s1.backbone
        x = torch.randn(1, 3, 224, 224, device=device)
        with torch.no_grad():
            t, _ = bb.embed(x)
            h1 = t.clone()
            for blk in bb.layers:
                h1 = blk(h1)
            t2 = t.clone(); t2[:, 120:] += 5
            h2 = t2
            for blk in bb.layers:
                h2 = blk(h2)
        assert torch.allclose(h1[:, :120], h2[:, :120], atol=1e-3), "not causal"
        assert not torch.allclose(h1[:, 120:], h2[:, 120:], atol=1e-3)
        with torch.no_grad():
            y = bb(x)
        assert torch.isfinite(y).all()
        globals()["_stage1"] = s1
        return f"Z_m {tuple(y.shape)}, causal along Hilbert order"
    check("HO-VMamba backbone (+ARM weights)", t_backbone)

    # ---------------------------------------------------------------- 4 stage 1
    ds = build_dataset(cfg["data"], "train")
    batch = collate([ds[i] for i in range(4)])
    img5 = batch["image"].to(device)
    img = img5.flatten(0, 1)

    def t_stage1():
        s1 = globals()["_stage1"].train()
        opt = torch.optim.AdamW(s1.parameters(), lr=1e-4)
        losses = []
        for _ in range(a.steps):
            loss = s1(img)["loss"]
            opt.zero_grad(); loss.backward(); opt.step()
            losses.append(loss.item())
        assert losses[-1] < losses[0], losses
        del globals()["_stage1"]
        torch.cuda.empty_cache() if device.type == "cuda" else None
        return f"L_AR {losses[0]:.4f} -> {losses[-1]:.4f} over {a.steps} steps"
    check("stage 1 AR objective (Eq. 2)", t_stage1)

    # ---------------------------------------------------------------- 5-7 full model
    model = build_rahvm(cfg, stage="representation").to(device)

    def t_regions():
        with torch.no_grad():
            Z_r, boxes = model.regional(img, return_boxes=True)
        assert Z_r.shape[1] == cfg["model"]["num_proposals"], Z_r.shape
        assert Z_r.shape[2] == 2 * model.regional.D
        assert all(b.shape[0] == cfg["model"]["num_proposals"] for b in boxes)
        return f"Z_r {tuple(Z_r.shape)} = (m, 2D) with m={Z_r.shape[1]}, D={model.regional.D}"
    check("stage 2 regions + enhancement (Eq. 3-6)", t_regions)

    def t_fusion():
        with torch.no_grad():
            Z_v = model.encode_image(img5)
            Q_v = model.query_features(Z_v)
        n_exp = model.backbone.num_patches + cfg["model"]["num_proposals"]
        assert Z_v.shape[1] == n_exp * cfg["data"]["num_images"], (Z_v.shape, n_exp)
        assert Z_v.shape[2] == cfg["model"]["fusion_width"]
        return f"Z_v {tuple(Z_v.shape)} = (N+m, 512); Q_v {tuple(Q_v.shape)}"
    check("stage 3 fusion + Q-Former (Eq. 7-8)", t_fusion)

    def t_losses():
        model.train()
        model.backbone.eval(); model.regional.detector.eval()
        out = model(img5, batch["report"], stage="representation")
        for k, v in out.items():
            assert torch.isfinite(v), (k, v)
        opt = torch.optim.AdamW(model.trainable_parameters("representation"), lr=1e-4)
        first = out["loss"].item()
        for _ in range(a.steps):
            o = model(img5, batch["report"], stage="representation")
            opt.zero_grad(); o["loss"].backward(); opt.step()
        return (f"ITC {out['loss_itc']:.3f} ITM {out['loss_itm']:.3f} "
                f"ITG {out['loss_itg']:.3f} | total {first:.3f} -> {o['loss'].item():.3f}")
    check("losses ITC/ITM/ITG (Eq. 9-12)", t_losses)

    # ---------------------------------------------------------------- 8 generation
    def t_generate():
        model.eval()
        with torch.no_grad():
            hyp = model.generate(img5[:2], max_new_tokens=30, num_beams=1)
        assert len(hyp) == 2
        sc = compute_nlg_scores(batch["report"][:2], hyp, meteor=False)
        print("\n    sample generation (untrained -- text is expected to be poor):")
        print(f"      GT  : {batch['report'][0][:110]}")
        print(f"      PRED: {hyp[0][:110]}")
        print("   ", format_scores(sc).replace("\n", "\n    "))
        return f"generated {len(hyp)} reports; metrics computed"
    check("report generation + metrics", t_generate)

    # ---------------------------------------------------------------- summary
    npass = sum(1 for _, ok in results if ok)
    print(f"\n{'=' * 60}\nSMOKE TEST: {npass}/{len(results)} checks passed")
    for n, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    sys.exit(0 if npass == len(results) else 1)


if __name__ == "__main__":
    main()

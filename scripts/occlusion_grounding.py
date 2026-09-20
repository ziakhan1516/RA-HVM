"""Controlled region-occlusion test of entity-to-region grounding.

Implements the protocol reviewer rK23 asked for: occlude a candidate lesion region, occlude a
*size-matched* non-lesion region, and compare the change in the corresponding finding against
the change in unrelated report content. The size-matched control is the point -- without it,
any drop could be generic sensitivity to image corruption rather than region-specific
dependence.

Measurement
-----------
For each study we compute teacher-forced negative log-likelihood of the ground-truth report,
per sentence, under three conditions:

  clean        the unmodified image
  lesion       the highest-scoring detector region is occluded (filled with the dataset mean)
  control      a box of identical area, placed elsewhere, is occluded

Two quantities are reported:

  effect      mean per-sentence dNLL under each occlusion, relative to clean. A grounded
              model should be hurt more by `lesion` than by `control`.
  focus       max_sentence(dNLL) / sum_sentences(dNLL) -- how concentrated the damage is.
              Grounding predicts a *concentrated* response (one finding disturbed);
              a model relying on a language prior responds diffusely, so focus stays near
              1/n_sentences. The paired lesion-vs-control comparison controls for the fact
              that any occlusion raises NLL somewhat.

A positive result is `lesion_effect > control_effect` together with
`lesion_focus > control_focus`. Both are reported with a paired bootstrap CI, because on a
few hundred studies these differences are small.

    python scripts/occlusion_grounding.py --config configs/iu_xray_small.yaml \
        --ckpt <generation checkpoint> --limit 200
"""
import argparse
import json
import os
import random
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.data.datasets import build_dataset, collate            # noqa: E402
from rahvm.models.build import build_rahvm, load_config           # noqa: E402
from torch.utils.data import DataLoader                           # noqa: E402


def split_sentences(text):
    parts = [s.strip() for s in re.split(r"(?<=[.])\s+", text) if s.strip()]
    return parts or [text]


@torch.no_grad()
def sentence_nlls(model, image, report, device):
    """Teacher-forced NLL of each sentence of `report`, conditioned on `image`."""
    sents = split_sentences(report)
    Q_v = model.query_features(model.encode_image(image))
    prefix = model.gpt_prefix_norm(model.gpt_proj(Q_v))
    tok = model.gpt_tokenizer(report, return_tensors="pt", truncation=True,
                              max_length=model.max_txt_len).to(device)
    ids = tok.input_ids
    emb = model.gpt2.transformer.wte(ids)
    inp = torch.cat([prefix, emb], dim=1)
    logits = model.gpt2(inputs_embeds=inp).logits
    # align: position (nq + t - 1) predicts token t
    nq = prefix.shape[1]
    lp = torch.log_softmax(logits[:, nq - 1:-1], dim=-1)
    tok_nll = -lp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)[0]      # (T,)

    # map each token back to a sentence by decoding prefixes
    bounds, cur = [], 0
    for s in sents:
        n = len(model.gpt_tokenizer(s).input_ids)
        bounds.append((cur, min(cur + n, tok_nll.shape[0])))
        cur += n
    out = []
    for a, b in bounds:
        out.append(float(tok_nll[a:b].mean()) if b > a else 0.0)
    return out


def occlude(img, box, fill):
    """img: (1,V,3,H,W). box: x0,y0,x1,y1 in pixels. Returns a copy with the box filled."""
    o = img.clone()
    x0, y0, x1, y1 = [int(v) for v in box]
    o[..., y0:y1, x0:x1] = fill
    return o


def matched_control_box(box, H, W, rng):
    """A box of identical width/height placed elsewhere, maximally displaced."""
    x0, y0, x1, y1 = [int(v) for v in box]
    bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
    best, bestd = None, -1
    for _ in range(40):                       # sample, keep the farthest non-overlapping one
        nx = rng.randint(0, max(W - bw, 1))
        ny = rng.randint(0, max(H - bh, 1))
        if not (nx < x1 and nx + bw > x0 and ny < y1 and ny + bh > y0):
            d = (nx - x0) ** 2 + (ny - y0) ** 2
            if d > bestd:
                best, bestd = (nx, ny, nx + bw, ny + bh), d
    return best or (0, 0, bw, bh)


def paired_bootstrap(a, b, iters=2000, seed=0):
    """95% CI on mean(a) - mean(b) for paired samples."""
    rng = random.Random(seed)
    n = len(a)
    diffs = [a[i] - b[i] for i in range(n)]
    means = []
    for _ in range(iters):
        s = [diffs[rng.randrange(n)] for _ in range(n)]
        means.append(sum(s) / n)
    means.sort()
    return (sum(diffs) / n, means[int(0.025 * iters)], means[int(0.975 * iters)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints/runs/occlusion_grounding.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    device = torch.device(a.device)
    cfg = load_config(a.config)
    cfg["model"]["resume"] = a.ckpt
    cfg["model"]["num_query_token"] = cfg["generation"].get("num_query_token", 64)
    model = build_rahvm(cfg, stage="generation").to(device).eval()
    assert model.regional is not None, "grounding test needs the regional branch"

    ds = build_dataset(cfg["data"], a.split)
    dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)
    rng = random.Random(a.seed)
    rows = []

    for i, batch in enumerate(dl):
        if i >= a.limit:
            break
        img = batch["image"].to(device)
        report = batch["report"][0]
        if len(split_sentences(report)) < 2:
            continue                              # focus is undefined for a single sentence
        flat = img.flatten(0, 1)
        H, W = flat.shape[-2:]
        fill = flat.mean()

        with torch.no_grad():
            _, boxes = model.regional(flat, return_boxes=True)
        lesion_box = boxes[0][0].tolist()         # highest-scoring detection
        ctrl_box = matched_control_box(lesion_box, H, W, rng)

        base = sentence_nlls(model, img, report, device)
        les = sentence_nlls(model, occlude(img, lesion_box, fill), report, device)
        ctl = sentence_nlls(model, occlude(img, ctrl_box, fill), report, device)

        def summarise(mod):
            # raw signed dNLL: clamping at 0 biases the mean upward and hides the case
            # where the decoder simply ignores the image (dNLL ~ 0 with random sign)
            d = [m - b for m, b in zip(mod, base)]
            tot = sum(abs(x) for x in d)
            focus = (max(abs(x) for x in d) / tot) if tot > 1e-9 else 1.0 / len(d)
            return sum(d) / len(d), focus, tot

        le, lf, lt = summarise(les)
        ce, cf, _ = summarise(ctl)
        rows.append({"id": batch["id"][0], "n_sent": len(base),
                     "lesion_effect": le, "control_effect": ce,
                     "lesion_focus": lf, "control_focus": cf,
                     "abs_shift": lt / len(base),
                     "clean_nll": sum(base) / len(base)})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1} studies", flush=True)

    if not rows:
        print("no usable studies")
        return
    le = [r["lesion_effect"] for r in rows]
    ce = [r["control_effect"] for r in rows]
    lf = [r["lesion_focus"] for r in rows]
    cf = [r["control_focus"] for r in rows]
    d_eff, lo_e, hi_e = paired_bootstrap(le, ce)
    d_foc, lo_f, hi_f = paired_bootstrap(lf, cf)

    print(f"\n{'=' * 66}\nRegion-occlusion grounding test  (n={len(rows)} studies)\n{'=' * 66}")
    print(f"  mean dNLL, lesion-region occluded   {sum(le) / len(le):.4f}")
    print(f"  mean dNLL, size-matched control     {sum(ce) / len(ce):.4f}")
    print(f"  difference (lesion - control)       {d_eff:+.4f}   95% CI [{lo_e:+.4f}, {hi_e:+.4f}]")
    print()
    print(f"  focus, lesion-region occluded       {sum(lf) / len(lf):.4f}")
    print(f"  focus, size-matched control         {sum(cf) / len(cf):.4f}")
    print(f"  difference (lesion - control)       {d_foc:+.4f}   95% CI [{lo_f:+.4f}, {hi_f:+.4f}]")
    # Prerequisite: does occluding anything move the decoder at all? If a large occlusion
    # shifts NLL by ~1e-5 while clean NLL is ~2, the decoder is running on the language prior
    # and neither contrast below is interpretable.
    shift = sum(r["abs_shift"] for r in rows) / len(rows)
    clean = sum(r["clean_nll"] for r in rows) / len(rows)
    rel = shift / max(clean, 1e-9)
    print()
    print(f"  visual dependence check: mean |dNLL| {shift:.6f} vs clean NLL {clean:.4f} "
          f"({rel:.2%})")
    if rel < 1e-3:
        print("  -> DECODER IGNORES THE IMAGE. Occluding any region changes the report")
        print("     likelihood by a negligible amount, so this model cannot be tested for")
        print("     grounding at all. Train to convergence before interpreting the numbers")
        print("     above; they are not evidence either way.")
        sig_e = sig_f = False
    else:
        sig_e, sig_f = lo_e > 1e-6, lo_f > 1e-6
        print(f"  region-specific effect  : {'YES' if sig_e else 'NO'}")
        print(f"  concentrated response   : {'YES' if sig_f else 'NO'}")
        if not (sig_e or sig_f):
            print("  -> no evidence that occluding the detected region matters more than")
            print("     occluding an equally large region elsewhere.")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"n": len(rows), "effect_diff": d_eff, "effect_ci": [lo_e, hi_e],
                   "focus_diff": d_foc, "focus_ci": [lo_f, hi_f], "rows": rows}, f, indent=2)
    print(f"\nreport -> {a.out}")


if __name__ == "__main__":
    main()

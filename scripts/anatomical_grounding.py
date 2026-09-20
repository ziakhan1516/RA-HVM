"""Entity-to-region grounding by anatomy-guided, size-matched occlusion (reviewer rK23 W3/S3).

`occlusion_grounding.py` occludes the detector's top box. Without VinDr weights that box is
not lesion-aware, so it cannot separate "lesion" from "non-lesion" occlusion. This script
instead localises the anatomy each report sentence talks about, using an independent
chest-X-ray anatomy segmenter (torchxrayvision PSPNet, 14 structures, never seen by RA-HVM),
and runs the controlled design the reviewer describes:

  For every test study with a frontal view, each sentence is mapped by keyword rules to the
  structure it describes (cardiac = heart + mediastinum + aorta; lungs; left lung; right
  lung). Then, per study:

  A. Cardiac vs lung crossover (double dissociation). Occlude the cardiac region, and
     separately a lung region of *identical box size* placed to avoid the cardiac mask.
     Measure the change in teacher-forced NLL of the cardiac sentence(s) and of the lung
     sentence(s). Grounding predicts each sentence is hurt more by occluding its own region:
         cardiac sentence : dNLL(cardiac occl.) > dNLL(lung occl.)
         lung sentence    : dNLL(lung occl.)    > dNLL(cardiac occl.)
     The interaction (difference-in-differences) is the grounding effect; the
     unrelated-sentence response removes generic sensitivity to image corruption.

  B. Laterality. For sentences naming one side ("right upper lobe nodule"), occlude that
     lung vs the mirrored, size-matched contralateral box.

  C. Scale check. Blank the whole image: if report NLL barely moves, the decoder is not
     using the image and A/B are uninterpretable (the previous 12 GB-card failure mode).

Every contrast is paired within study and reported with a paired bootstrap 95% CI and a
sign-flip permutation p-value. Occluded pixels are set to the dataset mean (0 after
normalisation), so no new edges or intensities are introduced beyond the box outline.

    python scripts/anatomical_grounding.py --config configs/iu_xray_final.yaml \
        --ckpt checkpoints/runs/iu_xray_final/generation/rahvm_generation_best.pth
"""
import argparse
import json
import os
import random
import re
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.data.datasets import build_transform, clean_report      # noqa: E402
from rahvm.models.build import build_rahvm, load_config              # noqa: E402

# ------------------------------------------------------------------ sentence -> anatomy
NEG = re.compile(r"\b(no|not|without|negative|normal|clear|unremarkable|intact|stable|"
                 r"within normal|free of|well[- ]aerated|well[- ]expanded|resolved|unchanged|"
                 r"improved)\b")
ZONES = {"upper": re.compile(r"\b(upper|apex|apical|apices|biapical)\b"),
         "middle": re.compile(r"\b(mid|middle|midlung|lingula\w*|perihilar|hilar|hila)\b"),
         "lower": re.compile(r"\b(lower|base|bases|basilar|basal|costophrenic|retrocardiac)\b")}


def sentence_zone(s):
    z = [k for k, rx in ZONES.items() if rx.search(s)]
    return z[0] if len(z) == 1 else None
GROUPS = {
    "cardiac": re.compile(r"\b(heart|cardiac|cardio ?mediastinal|cardiomegaly|mediastin\w*|"
                          r"aort\w*|pericardial)\b"),
    "lung": re.compile(r"\b(lungs?|pulmonary|airspace|consolidation|pneumothora\w*|effusions?|"
                       r"edema|atelectasis|opacit\w*|nodules?|granulomas?|emphysema|lobe|"
                       r"midlung|infiltrates?|pneumonia|interstitial|hyperinflat\w*|scar\w*)\b"),
}
OTHER = re.compile(r"\b(spine|spondylosis|vertebra\w*|osseous|bony|bones?|rib|ribs|clavicle|"
                   r"sternotomy|diaphragm\w*|abdomen|soft tissue)\b")


def sentence_group(s):
    """Return 'cardiac' / 'lung' when a sentence talks about exactly one of them."""
    hit = [g for g, rx in GROUPS.items() if rx.search(s)]
    if len(hit) != 1 or OTHER.search(s):
        return None
    return hit[0]


def sentence_side(s):
    r, l = bool(re.search(r"\bright\b", s)), bool(re.search(r"\bleft\b", s))
    if r == l or not GROUPS["lung"].search(s):
        return None
    return "right" if r else "left"


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.])\s+", text) if s.strip()]


# ------------------------------------------------------------------ anatomy segmentation
class Anatomy:
    def __init__(self, device):
        import torchxrayvision as xrv
        self.xrv = xrv
        self.seg = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
        self.t = self.seg.targets
        self.device = device

    @torch.no_grad()
    def __call__(self, pil, size):
        g = np.asarray(pil.convert("L"), dtype=np.float32)
        x = self.xrv.datasets.normalize(g, 255)
        x = torch.from_numpy(x)[None, None].to(self.device)
        x = torch.nn.functional.interpolate(x, size=(512, 512), mode="bilinear",
                                            align_corners=False)
        m = torch.sigmoid(self.seg(x))[0]
        m = torch.nn.functional.interpolate(m[None], size=(size, size), mode="bilinear",
                                            align_corners=False)[0] > 0.5
        get = lambda n: m[self.t.index(n)]                                  # noqa: E731
        return {"cardiac": get("Heart") | get("Mediastinum") | get("Aorta"),
                "left": get("Left Lung"), "right": get("Right Lung"),
                "lung": get("Left Lung") | get("Right Lung")}


def bbox(mask):
    ys, xs = torch.nonzero(mask, as_tuple=True)
    if len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def place_box(w, h, H, W, allow, avoid):
    """Size-matched (w, h) box maximising coverage of `allow` while minimising `avoid`."""
    best, bs = None, -1e9
    a, v = allow.float(), avoid.float()
    ia = torch.nn.functional.pad(a.cumsum(0).cumsum(1), (1, 0, 1, 0))
    iv = torch.nn.functional.pad(v.cumsum(0).cumsum(1), (1, 0, 1, 0))
    for y in range(0, max(H - h, 0) + 1, 4):
        for x in range(0, max(W - w, 0) + 1, 4):
            sa = ia[y + h, x + w] - ia[y, x + w] - ia[y + h, x] + ia[y, x]
            sv = iv[y + h, x + w] - iv[y, x + w] - iv[y + h, x] + iv[y, x]
            sc = float(sa - 4 * sv)
            if sc > bs:
                best, bs = (x, y, x + w, y + h), sc
    return best


def mirror_box(box, side_mask):
    """Box of the same size centred on the contralateral lung's centroid."""
    x0, y0, x1, y1 = box
    ys, xs = torch.nonzero(side_mask, as_tuple=True)
    cy, cx = int(ys.float().mean()), int(xs.float().mean())
    H, W = side_mask.shape
    w, h = x1 - x0, y1 - y0
    nx = min(max(cx - w // 2, 0), W - w)
    ny = min(max(cy - h // 2, 0), H - h)
    return nx, ny, nx + w, ny + h


def overlap(box, mask):
    x0, y0, x1, y1 = box
    return float(mask[y0:y1, x0:x1].float().sum() / max(mask.float().sum(), 1))


# ------------------------------------------------------------------ likelihoods
@torch.no_grad()
def sentence_nlls(model, image, sents, device):
    """Mean teacher-forced token NLL of each sentence of the report, given the image."""
    tokz = model.gpt_tokenizer
    report = " ".join(sents)
    Q_v = model.query_features(model.encode_image(image))
    prefix = model.gpt_prefix_norm(model.gpt_proj(Q_v))
    ids = tokz(report, return_tensors="pt", truncation=True,
               max_length=model.max_txt_len).input_ids.to(device)
    inp = torch.cat([prefix, model.gpt2.transformer.wte(ids)], dim=1)
    logits = model.gpt2(inputs_embeds=inp).logits.float()
    nq = prefix.shape[1]
    lp = torch.log_softmax(logits[:, nq - 1:-1], dim=-1)
    tok = -lp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)[0]
    # GPT-2 pre-tokenises on whitespace, so the token count of each sentence prefix gives
    # exact sentence boundaries (tokenising sentences separately would not).
    out, prev = [], 0
    for k in range(1, len(sents) + 1):
        end = min(len(tokz(" ".join(sents[:k])).input_ids), tok.shape[0])
        out.append(float(tok[prev:end].mean()) if end > prev else float("nan"))
        prev = end
    return out


def occlude_mask(img, mask):
    o = img.clone()
    o[..., mask] = 0.0                  # dataset mean after normalisation
    return o


def farthest_pixels(mask, ref, n):
    """The n pixels of `mask` farthest from the centroid of `ref` (lateral lung periphery)."""
    ys, xs = torch.nonzero(mask, as_tuple=True)
    ry, rx = torch.nonzero(ref, as_tuple=True)
    d = (ys.float() - ry.float().mean()) ** 2 + (xs.float() - rx.float().mean()) ** 2
    idx = torch.topk(d, min(n, len(d))).indices
    out = torch.zeros_like(mask)
    out[ys[idx], xs[idx]] = True
    return out


def zone_mask(lung, zone):
    """Upper / middle / lower third of one lung mask by its own vertical extent."""
    if zone is None:
        return lung
    ys = torch.nonzero(lung, as_tuple=True)[0]
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    cut = [y0 + (y1 - y0) * k // 3 for k in range(4)]
    k = {"upper": 0, "middle": 1, "lower": 2}[zone]
    out = torch.zeros_like(lung)
    out[cut[k]:cut[k + 1]] = lung[cut[k]:cut[k + 1]]
    return out


def occlude(img, box):
    o = img.clone()
    x0, y0, x1, y1 = box
    o[..., y0:y1, x0:x1] = 0.0          # dataset mean after normalisation
    return o


# ------------------------------------------------------------------ stats
def paired_stats(d, iters=5000, seed=0):
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    boots = rng.choice(d, size=(iters, len(d)), replace=True).mean(1)
    signs = rng.choice([-1.0, 1.0], size=(iters, len(d)))
    perm = np.abs((signs * d).mean(1))
    p = float((1 + (perm >= abs(d.mean())).sum()) / (iters + 1))
    return {"n": int(len(d)), "mean": float(d.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "frac_positive": float((d > 0).mean()), "p_perm": p}


def fmt(name, s, unit=""):
    if not s.get("n"):
        return f"  {name:<52} n=0"
    return (f"  {name:<52} {s['mean']:+.4f}{unit}  CI [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]"
            f"  >0 in {s['frac_positive']:.0%}  p={s['p_perm']:.4f}  (n={s['n']})")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/anatomical_grounding.json")
    ap.add_argument("--mode", choices=["box", "mask"], default="mask",
                    help="mask: pixel-exact anatomical occlusion (default); box: bounding boxes")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    device = torch.device(a.device)
    cfg = load_config(a.config)
    cfg["model"]["resume"] = a.ckpt
    cfg["model"]["num_query_token"] = cfg["generation"].get("num_query_token", 64)
    model = build_rahvm(cfg, stage="generation").to(device).eval()
    anat = Anatomy(device)
    size = cfg["data"].get("image_size", 224)
    tf = build_transform(size, train=False)
    d = cfg["data"]
    recs = [json.loads(line) for line in open(d["jsonl"][a.split], encoding="utf-8")]
    if a.limit:
        recs = recs[:a.limit]

    rows = []
    for i, r in enumerate(recs):
        sents = split_sentences(" ".join(clean_report(r[d.get("text_field", "response")])
                                         .split()[: d.get("max_words", 60)]))
        if len(sents) < 2:
            continue
        # frontal view = the one whose segmentation shows two substantial lungs
        best = None
        for p in r["images"][:2]:
            parts = p.replace("\\", "/").strip("/").split("/")
            pil = Image.open(os.path.join(d["image_root"], *parts[-2:]))
            m = anat(pil, size)
            score = min(float(m["left"].float().mean()), float(m["right"].float().mean()))
            if best is None or score > best[0]:
                best = (score, pil, m)
        score, pil, masks = best
        if score < 0.04:
            continue
        img = tf(pil.convert("RGB"))[None, None].to(device)       # (1, 1, 3, H, W)
        groups = [sentence_group(s) for s in sents]
        sides = [sentence_side(s) for s in sents]
        clean = sentence_nlls(model, img, sents, device)
        blank = sentence_nlls(model, torch.zeros_like(img), sents, device)
        row = {"id": parts[-2], "n_sent": len(sents), "clean_nll": float(np.nanmean(clean)),
               "blank_dnll": float(np.nanmean(np.array(blank) - np.array(clean)))}

        # ---- A: cardiac vs lung crossover
        cb = bbox(masks["cardiac"])
        cm = masks["cardiac"] & ~masks["lung"]
        if a.mode == "mask" and int(cm.sum()) < 100:
            cb = None                           # cardiac region hidden inside the lung masks
        if cb and "cardiac" in groups and "lung" in groups:
            if a.mode == "mask":
                # pixel-exact: cardiomediastinal pixels vs the same number of lung pixels,
                # neither overlapping the other structure
                lm = farthest_pixels(masks["lung"] & ~masks["cardiac"], cm, int(cm.sum()))
                occ_c, occ_l = occlude_mask(img, cm), occlude_mask(img, lm)
                w = h = int(round(float(cm.sum()) ** 0.5))
                ov_c = float((lm & masks["cardiac"]).sum() / masks["cardiac"].sum())
                ov_l = float(lm.sum() / masks["lung"].sum())
            else:
                w, h = cb[2] - cb[0], cb[3] - cb[1]
                lb = place_box(w, h, size, size, allow=masks["lung"], avoid=masks["cardiac"])
                occ_c, occ_l = occlude(img, cb), occlude(img, lb)
                ov_c, ov_l = overlap(lb, masks["cardiac"]), overlap(lb, masks["lung"])
            dc = np.array(sentence_nlls(model, occ_c, sents, device)) - clean
            dl = np.array(sentence_nlls(model, occ_l, sents, device)) - clean
            ci = [k for k, g in enumerate(groups) if g == "cardiac"]
            li = [k for k, g in enumerate(groups) if g == "lung"]
            row["cross"] = {
                "card_sent_card_occ": float(np.nanmean(dc[ci])),
                "card_sent_lung_occ": float(np.nanmean(dl[ci])),
                "lung_sent_card_occ": float(np.nanmean(dc[li])),
                "lung_sent_lung_occ": float(np.nanmean(dl[li])),
                "box_area_frac": w * h / size ** 2,
                "ctrl_overlap_cardiac": ov_c,
                "ctrl_overlap_lung": ov_l,
                "card_abnormal": any(not NEG.search(sents[k]) for k in ci),
                "lung_abnormal": any(not NEG.search(sents[k]) for k in li),
            }

        # ---- B: laterality
        lat = []
        for k, sd in enumerate(sides):
            if sd is None:
                continue
            other = "left" if sd == "right" else "right"
            tb = bbox(masks[sd])
            if tb is None or masks[other].sum() == 0:
                continue
            zone = sentence_zone(sents[k])
            if a.mode == "mask":
                tm, om = zone_mask(masks[sd], zone), zone_mask(masks[other], zone)
                ratio = float(tm.sum()) / max(float(om.sum()), 1.0)
                if not 0.5 <= ratio <= 2.0:
                    continue                     # not size-matched enough to compare
                dt = sentence_nlls(model, occlude_mask(img, tm), sents, device)
                do = sentence_nlls(model, occlude_mask(img, om), sents, device)
            else:
                ratio, ob = 1.0, mirror_box(tb, masks[other])
                dt = sentence_nlls(model, occlude(img, tb), sents, device)
                do = sentence_nlls(model, occlude(img, ob), sents, device)
            rest = [j for j in range(len(sents)) if j != k]
            lat.append({"sentence": sents[k], "side": sd,
                        "same_side": dt[k] - clean[k], "contra_side": do[k] - clean[k],
                        "rest_same": float(np.nanmean([dt[j] - clean[j] for j in rest])),
                        "rest_contra": float(np.nanmean([do[j] - clean[j] for j in rest])),
                        "abnormal": not NEG.search(sents[k]), "zone": zone,
                        "area_ratio": ratio})
        if lat:
            row["laterality"] = lat
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(recs)} studies", flush=True)

    # ------------------------------------------------------------------ summary
    res = {"n_studies": len(rows), "ckpt": a.ckpt, "split": a.split, "mode": a.mode}
    blank = [r["blank_dnll"] for r in rows]
    clean = [r["clean_nll"] for r in rows]
    res["blank"] = paired_stats(blank)
    res["clean_nll_mean"] = float(np.mean(clean))

    X = [r["cross"] for r in rows if "cross" in r]
    cc = np.array([x["card_sent_card_occ"] for x in X])
    cl = np.array([x["card_sent_lung_occ"] for x in X])
    lc = np.array([x["lung_sent_card_occ"] for x in X])
    ll = np.array([x["lung_sent_lung_occ"] for x in X])
    res["cross"] = {
        "cardiac_sentence: own - other region": paired_stats(cc - cl),
        "lung_sentence: own - other region": paired_stats(ll - lc),
        "cardiac occlusion: cardiac - lung sentence": paired_stats(cc - lc),
        "lung occlusion: lung - cardiac sentence": paired_stats(ll - cl),
        "interaction (difference-in-differences)": paired_stats((cc - cl) + (ll - lc)),
        "mean_dnll": {"card_sent_card_occ": float(np.nanmean(cc)) if len(cc) else None,
                      "card_sent_lung_occ": float(np.nanmean(cl)) if len(cl) else None,
                      "lung_sent_card_occ": float(np.nanmean(lc)) if len(lc) else None,
                      "lung_sent_lung_occ": float(np.nanmean(ll)) if len(ll) else None},
        "box_area_frac": float(np.mean([x["box_area_frac"] for x in X])) if X else None,
        "ctrl_overlap_cardiac": float(np.mean([x["ctrl_overlap_cardiac"] for x in X])) if X else None,
    }
    ab = [x for x in X if x["card_abnormal"]]
    res["cross"]["abnormal cardiac sentences: own - other region"] = paired_stats(
        [x["card_sent_card_occ"] - x["card_sent_lung_occ"] for x in ab])
    ab = [x for x in X if x["lung_abnormal"]]
    res["cross"]["abnormal lung sentences: own - other region"] = paired_stats(
        [x["lung_sent_lung_occ"] - x["lung_sent_card_occ"] for x in ab])

    L = [e for r in rows for e in r.get("laterality", [])]
    res["laterality"] = {
        "sentence: same-side - contralateral occlusion": paired_stats(
            [e["same_side"] - e["contra_side"] for e in L]),
        "interaction vs rest of report": paired_stats(
            [(e["same_side"] - e["contra_side"]) - (e["rest_same"] - e["rest_contra"]) for e in L]),
        "abnormal only: same-side - contralateral": paired_stats(
            [e["same_side"] - e["contra_side"] for e in L if e["abnormal"]]),
        "zoned sentences only: same-side - contralateral": paired_stats(
            [e["same_side"] - e["contra_side"] for e in L if e.get("zone")]),
    }

    print(f"\n{'=' * 100}\nAnatomy-guided occlusion grounding  ({a.split}, {len(rows)} studies)\n{'=' * 100}")
    print(f"  clean report NLL {res['clean_nll_mean']:.4f}")
    print(fmt("whole image blanked: dNLL (scale check)", res["blank"]))
    print(f"\n  A. cardiac vs lung crossover (n={len(X)}; box = {res['cross']['box_area_frac'] or 0:.1%} of image,"
          f" control box overlaps {res['cross']['ctrl_overlap_cardiac'] or 0:.1%} of the cardiac mask)")
    for k, v in res["cross"].items():
        if isinstance(v, dict) and "n" in v:
            print(fmt(k, v))
    print(f"     mean dNLL: {res['cross']['mean_dnll']}")
    print(f"\n  B. laterality (n={len(L)} lateralised sentences)")
    for k, v in res["laterality"].items():
        print(fmt(k, v))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"summary": res, "rows": rows}, f, indent=2)
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()

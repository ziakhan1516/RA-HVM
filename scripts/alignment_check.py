"""Does the Q-Former connect a radiograph with its own report? Test of a representation-stage checkpoint.

Two measurements on the test split:
  * matching head: area under the ROC curve (AUC) for matched pairs against pairs in which the report comes
    from another study with a different text (0.5 = guessing);
  * contrastive similarity: rank of the study's own report among all test reports with a different text,
    as a percentile (50 = guessing).
CIs are 95% bootstrap intervals over studies.

    python scripts/alignment_check.py --config configs/iu_xray_full.yaml \
        --ckpt checkpoints/runs/iu_xray/representation/rahvm_representation_best.pth --out runs/alignment.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rahvm.engine.trainer import make_loaders                    # noqa: E402
from rahvm.models.build import build_rahvm, load_config          # noqa: E402


def auc(pos, neg):
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--negatives", type=int, default=5, help="mismatched reports per study")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg["model"]["resume"] = a.ckpt
    cfg["model"]["num_query_token"] = cfg["representation"].get("num_query_token", 16)
    dev = torch.device(a.device)
    m = build_rahvm(cfg, stage="representation").to(dev).eval()

    Z, V, reps = [], [], []
    for b in make_loaders(cfg["data"], a.batch_size, splits=(a.split,))[a.split]:
        z = m.encode_image(b["image"].to(dev))
        V.append(F.normalize(m.vision_proj(m.query_features(z)), dim=-1).float().cpu())
        Z.append(z.float().cpu())
        reps += b["report"]
    Z, V, n = torch.cat(Z), torch.cat(V), len(reps)

    T = []
    for i in range(0, n, 64):
        tok = m.text_tokenizer(reps[i:i + 64], padding="max_length", truncation=True,
                               max_length=m.max_txt_len, return_tensors="pt").to(dev)
        T.append(F.normalize(m.text_proj(m.text_encoder(**tok).last_hidden_state[:, 0]), dim=-1).float().cpu())
    sim = torch.einsum("iqe,je->ijq", V, torch.cat(T)).max(-1).values.numpy()
    text = np.array(reps)
    pct = np.array([100 * ((sim[i][text != text[i]] < sim[i, i]).mean()
                           + 0.5 * (sim[i][text != text[i]] == sim[i, i]).mean()) for i in range(n)])

    rng = np.random.default_rng(0)
    neg = np.array([rng.choice(np.flatnonzero(text != text[i]), a.negatives, replace=False) for i in range(n)])

    def match(img_idx, rep_idx):
        out = []
        for i in range(0, len(img_idx), 32):
            tok = m.qf_tokenizer([reps[j] for j in rep_idx[i:i + 32]], padding="max_length", truncation=True,
                                 max_length=m.max_txt_len, return_tensors="pt").to(dev)
            q = m.qformer(Z[img_idx[i:i + 32]].to(dev), text_ids=tok.input_ids, text_mask=tok.attention_mask,
                          bidirectional=True)["query_output"]
            out.append(m.itm_head(q).mean(1).float().softmax(-1)[:, 1].cpu())
        return torch.cat(out).numpy()

    idx = np.arange(n)
    pos = match(idx, idx)
    ng = match(np.repeat(idx, a.negatives), neg.ravel()).reshape(n, -1)
    boot = [rng.integers(0, n, n) for _ in range(a.iters)]
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    res = {"n": n, "ckpt": os.path.basename(a.ckpt), "negatives_per_study": a.negatives,
           "matching_auc": float(auc(pos, ng.ravel())),
           "matching_auc_ci95": ci([auc(pos[b], ng[b].ravel()) for b in boot]),
           "match_probability_matched": float(pos.mean()), "match_probability_mismatched": float(ng.mean()),
           "own_report_percentile": float(pct.mean()),
           "own_report_percentile_ci95": ci([pct[b].mean() for b in boot])}
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

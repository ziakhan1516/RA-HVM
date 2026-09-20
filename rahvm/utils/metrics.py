"""Evaluation metrics (paper Sec. 3.3).

NLG          : BLEU-1..4, METEOR, ROUGE-L, CIDEr via pycocoevalcap, the same package
               R2Gen uses, so numbers are comparable to the reported baselines.
Semantic /   : BERTScore, RadGraph-F1 and RaTEScore are optional extras -- they pull in
clinical       large models, so they are only computed when the package is installed and
               the caller asks for them.
"""


def _as_dicts(gts, res):
    """Accept parallel lists or {id: [str]} dicts; return the pycocoevalcap format."""
    if isinstance(gts, dict):
        return ({k: (v if isinstance(v, list) else [v]) for k, v in gts.items()},
                {k: (v if isinstance(v, list) else [v]) for k, v in res.items()})
    g = {str(i): [t if t.strip() else "empty"] for i, t in enumerate(gts)}
    r = {str(i): [t if t.strip() else "empty"] for i, t in enumerate(res)}
    return g, r


_METEOR_BROKEN = False          # sticky: once it hangs, it stays hung (the JVM holds a lock)


def _meteor(g, r, timeout=120):
    """METEOR via pycocoevalcap, guarded by a timeout.

    The scorer talks to a Java subprocess over pipes. When the parent's stdout is a
    redirected file (background runs, nohup, CI) that exchange can deadlock rather than
    raise, which would hang training. Run it on a daemon thread and give up on timeout.
    """
    global _METEOR_BROKEN
    if _METEOR_BROKEN:
        return float("nan")
    import concurrent.futures as cf

    def run():
        from pycocoevalcap.meteor.meteor import Meteor
        return float(Meteor().compute_score(g, r)[0])

    ex = cf.ThreadPoolExecutor(max_workers=1)
    try:
        return ex.submit(run).result(timeout=timeout)
    except Exception:
        _METEOR_BROKEN = True
        return float("nan")
    finally:
        ex.shutdown(wait=False)


def r2gen_normalize(text):
    """R2Gen-style text normalisation used by the published IU X-Ray / MIMIC baselines:
    lowercase, punctuation other than '.' removed, '.' split off as its own token."""
    import re
    t = re.sub(r"[^a-z0-9. ]", " ", text.lower())
    t = re.sub(r"\.+", " . ", t)
    return re.sub(r"\s+", " ", t).strip()


def compute_nlg_scores(gts, res, verbose=False, meteor=True, meteor_timeout=120,
                       normalize=False):
    """gts/res: parallel lists of reference / generated reports (or id-keyed dicts).

    normalize=True scores both sides after `r2gen_normalize`, so systems whose tokenizers
    drop commas (R2Gen) are not penalised for punctuation rather than content.
    """
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    if normalize:
        gts, res = [r2gen_normalize(t) for t in gts], [r2gen_normalize(t) for t in res]
    g, r = _as_dicts(gts, res)
    out = {}
    score, _ = Bleu(4).compute_score(g, r, verbose=0)
    for i, s in enumerate(score):
        out[f"BLEU_{i + 1}"] = float(s)
    out["ROUGE_L"] = float(Rouge().compute_score(g, r)[0])
    out["CIDEr"] = float(Cider().compute_score(g, r)[0])
    if meteor:
        out["METEOR"] = _meteor(g, r, meteor_timeout)
        if verbose and out["METEOR"] != out["METEOR"]:
            print("[metrics] METEOR unavailable (no JRE, or the Java bridge stalled); skipped")
    return out


def compute_bertscore(gts, res, model_type=None, device=None):
    """BERTScore F1 (Zhang et al., 2020). Requires `pip install bert-score`."""
    from bert_score import score as bs
    g, r = (list(gts), list(res)) if not isinstance(gts, dict) else \
        ([v[0] for v in gts.values()], [v[0] for v in res.values()])
    kw = {"lang": "en"} if model_type is None else {"model_type": model_type}
    _, _, f1 = bs(r, g, device=device, verbose=False, **kw)
    return {"BERTScore": float(f1.mean())}


def _tokenizer_compat():
    """transformers 5 removed `encode_plus`/`batch_encode_plus`; radgraph and f1chexbert
    still call them. Both were thin aliases of `__call__`, so restore them as such."""
    from transformers import PreTrainedTokenizerBase as T
    if not hasattr(T, "encode_plus"):
        T.encode_plus = lambda self, *a, **k: self(*a, **k)
    if not hasattr(T, "batch_encode_plus"):
        T.batch_encode_plus = lambda self, *a, **k: self(*a, **k)


def compute_radgraph_f1(gts, res):
    """RadGraph-F1 (Jain et al., 2021). Requires `pip install radgraph`."""
    _tokenizer_compat()
    from radgraph import F1RadGraph
    g, r = (list(gts), list(res)) if not isinstance(gts, dict) else \
        ([v[0] for v in gts.values()], [v[0] for v in res.values()])
    f1, _, _, _ = F1RadGraph(reward_level="partial")(hyps=r, refs=g)
    return {"RadGraph_F1": float(f1)}


def compute_chexbert_f1(gts, res, device=None):
    """Disease-label precision / recall / F1 via CheXbert (`pip install f1chexbert`).

    Labels both the reference and the generated report over the 14 CheXpert findings and
    scores agreement, which separates *which findings* the model gets right from surface
    n-gram overlap. Reported micro and macro over all 14, plus the 5-finding subset
    (Cardiomegaly, Edema, Consolidation, Atelectasis, Pleural Effusion) commonly used in
    radiology-report work.
    """
    _tokenizer_compat()
    from f1chexbert import F1CheXbert
    g, r = (list(gts), list(res)) if not isinstance(gts, dict) else \
        ([v[0] for v in gts.values()], [v[0] for v in res.values()])
    import numpy as np
    from sklearn.metrics import classification_report
    f1c = F1CheXbert(device=device)
    # F1CheXbert.forward calls a private sklearn helper whose signature changed in
    # sklearn 1.9; label with its public get_label() and build the same reports here.
    G = np.array([f1c.get_label(t) for t in g])
    R = np.array([f1c.get_label(t) for t in r])
    i5 = f1c.target_names_5_index
    cr = classification_report(G, R, target_names=f1c.target_names, output_dict=True,
                               zero_division=0)
    cr5 = classification_report(G[:, i5], R[:, i5], target_names=f1c.target_names_5,
                                output_dict=True, zero_division=0)
    out = {}
    for tag, rep in (("14", cr), ("5", cr5)):
        for avg in ("micro avg", "macro avg"):
            if avg in rep:
                k = avg.split()[0]
                out[f"CheXbert{tag}_{k}_P"] = float(rep[avg]["precision"])
                out[f"CheXbert{tag}_{k}_R"] = float(rep[avg]["recall"])
                out[f"CheXbert{tag}_{k}_F1"] = float(rep[avg]["f1-score"])
    return out


def compute_ratescore(gts, res):
    """RaTEScore (Zhao et al., 2024). Requires `pip install RaTEScore`."""
    from RaTEScore import RaTEScore
    g, r = (list(gts), list(res)) if not isinstance(gts, dict) else \
        ([v[0] for v in gts.values()], [v[0] for v in res.values()])
    s = RaTEScore().compute_score(r, g)
    return {"RaTEScore": float(sum(s) / len(s))}


def compute_all(gts, res, extras=(), verbose=True, meteor=True):
    """extras: any of 'bertscore', 'radgraph', 'ratescore'."""
    out = compute_nlg_scores(gts, res, verbose=verbose, meteor=meteor)
    fns = {"bertscore": compute_bertscore, "radgraph": compute_radgraph_f1,
           "ratescore": compute_ratescore, "chexbert": compute_chexbert_f1}
    for name in extras:
        try:
            out.update(fns[name](gts, res))
        except Exception as e:
            if verbose:
                print(f"[metrics] {name} unavailable ({type(e).__name__}: {e}); skipped")
    return out


def format_scores(scores, title=""):
    keys = ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4", "METEOR", "ROUGE_L", "CIDEr",
            "BERTScore", "RadGraph_F1", "RaTEScore",
            "CheXbert14_micro_P", "CheXbert14_micro_R", "CheXbert14_micro_F1",
            "CheXbert14_macro_F1", "CheXbert5_micro_F1"]
    rows = [f"{k:<12} {scores[k]:.4f}" for k in keys if k in scores]
    if "visual_dependence" in scores:
        rows.append(f"{'visual dep':<12} {scores['visual_dependence']:.2e}"
                    f"{'  <-- image ignored' if scores['visual_dependence'] < 1e-3 else ''}")
    if "unique_preds" in scores:
        rows.append(f"{'distinct':<12} {scores['unique_preds']} unique "
                    f"({scores.get('distinct_ratio', 0):.1%})")
    head = f"--- {title} ---" if title else "---"
    return "\n".join([head] + rows)

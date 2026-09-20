"""RA-HVM: Region-Aware Hilbert-Ordered Vision Mamba for radiology report generation.

Stage 3 fusion (Sec. 2.1.3) and visual-language alignment (Sec. 2.1.4):

    Z_m = f_HO-VMamba^frozen(T_H)  in R^{N x d}                          (Eq. 7)
    Z_v = [ W_m Z_m ; W_r Z_r ]    in R^{(N+m) x 512}
    Q_v = QFormer(Q, Z_v)                                                (Eq. 8)
    L   = L_ITC + L_ITM + L_ITG                                          (Eq. 9-12)

Trainable parameters follow Sec. 3.2:
  * representation learning - only the Q-Former (16 queries); visual encoders and
    ClinicalBERT frozen.
  * report generation       - Q-Former (64 queries), the projection layer, and only the
    GPT-2 LM head; the GPT-2 transformer body stays frozen.
"""
import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ho_vmamba import HOVMamba
from .qformer import QFormer, load_bert_into_qformer
from .region_branch import RegionalBranch


def _freeze(module, flag=True):
    for p in module.parameters():
        p.requires_grad_(not flag)
    return module


class RAHVM(nn.Module):
    def __init__(self, backbone: HOVMamba, regional: RegionalBranch = None,
                 num_query_token=32, fusion_width=512, embed_dim=256,
                 bert_dir=None, clinicalbert_dir=None, gpt2_dir=None,
                 max_txt_len=100, freeze_backbone=True, freeze_gpt2_body=True,
                 use_regional=True, use_qformer=True):
        super().__init__()
        self.backbone = backbone
        self.use_regional = use_regional and regional is not None
        self.regional = regional if self.use_regional else None
        self.use_qformer = use_qformer
        self.max_txt_len = max_txt_len

        if freeze_backbone:
            _freeze(self.backbone)
            self.backbone.eval()

        # ---- Frozen-feature standardization (fixed per-channel whitening, fitted once).
        # Frozen ImageNet-initialized features of different chest X-rays are nearly
        # collinear (mean-pooled cosine 0.99; one outlier channel at |mean| 21 vs a median
        # of 0.4), so after cross-attention averages over 246 tokens the Q-Former output
        # is almost identical for every image and the decoder learns to ignore it.
        # Subtracting the dataset mean and dividing by the std per channel keeps the
        # positional/anatomical structure but restores the between-image signal. Identity
        # until fit_feature_stats() is called; stored in checkpoints as buffers.
        self.register_buffer("zm_mean", torch.zeros(backbone.embed_dim))
        self.register_buffer("zm_std", torch.ones(backbone.embed_dim))
        self.register_buffer("feat_fitted", torch.zeros(()))

        # ---- Stage 3 fusion: project both streams to a common width, concat over tokens
        self.proj_m = nn.Linear(backbone.embed_dim, fusion_width)
        if self.use_regional:
            self.proj_r = nn.Linear(self.regional.out_dim, fusion_width)
        self.fusion_norm = nn.LayerNorm(fusion_width)

        # ---- Q-Former (Eq. 8)
        if use_qformer:
            self.qformer = QFormer(num_query_token=num_query_token, vision_width=fusion_width,
                                   max_text_len=max_txt_len + 2)
            if bert_dir:
                load_bert_into_qformer(self.qformer, bert_dir)
                # the Q-Former's own text side (ITM) uses BERT-base-uncased's vocabulary
                from transformers import BertTokenizer
                self.qf_tokenizer = BertTokenizer.from_pretrained(bert_dir)
            qdim = self.qformer.hidden
        else:   # w/o Q-Former ablation: mean-pool the fused sequence into pseudo-queries
            self.qformer = None
            qdim = fusion_width
            self.no_qformer_pool = nn.Linear(fusion_width, fusion_width)
        self.qdim = qdim

        # ---- ITC / ITM heads
        self.vision_proj = nn.Linear(qdim, embed_dim)
        self.itm_head = nn.Linear(qdim, 2)
        self.temp = nn.Parameter(0.07 * torch.ones([]))          # learnable tau, Eq. 9

        # ---- frozen ClinicalBERT text encoder (Eq. 9/10 text side)
        self.text_encoder = None
        if clinicalbert_dir:
            from transformers import AutoModel, AutoTokenizer
            self.text_tokenizer = AutoTokenizer.from_pretrained(clinicalbert_dir)
            self.text_encoder = _freeze(AutoModel.from_pretrained(clinicalbert_dir)).eval()
            self.text_proj = nn.Linear(self.text_encoder.config.hidden_size, embed_dim)

        # ---- GPT-2 decoder (Eq. 11)
        self.gpt2 = None
        if gpt2_dir:
            from transformers import GPT2LMHeadModel, GPT2Tokenizer
            self.gpt_tokenizer = GPT2Tokenizer.from_pretrained(gpt2_dir)
            self.gpt_tokenizer.pad_token = self.gpt_tokenizer.eos_token
            self.gpt2 = GPT2LMHeadModel.from_pretrained(gpt2_dir)
            if freeze_gpt2_body:
                _freeze(self.gpt2)
                _freeze(self.gpt2.lm_head, False)      # "only the GPT-2 LM head" is trained
            # The projection layer (Sec. 2.1.4). A bare Linear with default init produces a
            # prefix whose per-token norm is ~65x GPT-2's own token embeddings (243 vs 3.7);
            # GPT-2's LayerNorms then wash out the image-dependent variation and the prefix
            # degenerates into a near-constant start signal -- the decoder keeps using it,
            # but stops responding to the image. Normalising and rescaling to the embedding
            # statistics keeps the prefix in the range the frozen decoder expects.
            n_embd = self.gpt2.config.n_embd
            self.gpt_proj = nn.Linear(qdim, n_embd)
            self.gpt_prefix_norm = nn.LayerNorm(n_embd)
            with torch.no_grad():
                self.gpt_prefix_norm.weight.fill_(
                    float(self.gpt2.transformer.wte.weight.std()))
                self.gpt_prefix_norm.bias.zero_()

    # ------------------------------------------------------------------ visual side
    def encode_image(self, image):
        """image: (B, V, 3, H, W) or (B, 3, H, W) -> Z_v (B, V*(N+m), 512)."""
        if image.dim() == 5:
            B, V = image.shape[:2]
            flat = image.flatten(0, 1)
        else:
            B, V, flat = image.shape[0], 1, image

        # When the backbone is frozen, skip building its graph. Otherwise inherit the ambient
        # grad mode -- forcing enable_grad() here would defeat the @torch.no_grad() on
        # generate()/evaluate() and blow up memory at inference.
        frozen = not any(p.requires_grad for p in self.backbone.parameters())
        with torch.no_grad() if frozen else contextlib.nullcontext():
            Z_m = self.backbone(flat)                       # (B*V, N, d)  Eq. 7
        Z_m = (Z_m - self.zm_mean) / self.zm_std
        parts = [self.proj_m(Z_m)]
        if self.use_regional:
            Z_r = self.regional(flat)                       # (B*V, m, 2D) Eq. 6
            parts.append(self.proj_r(Z_r))
        Z_v = torch.cat(parts, dim=1)                       # (B*V, N+m, 512)
        Z_v = Z_v.view(B, V * Z_v.shape[1], Z_v.shape[2])   # multi-view -> one sequence
        return self.fusion_norm(Z_v)

    @torch.no_grad()
    def fit_feature_stats(self, loader, device, n_batches=40):
        """Per-channel mean/std of the frozen backbone and RoI features over the train set."""
        s_m = s2_m = n_m = s_r = s2_r = n_r = 0
        for i, batch in enumerate(loader):
            if i >= n_batches:
                break
            flat = batch["image"].to(device).flatten(0, 1)
            Z = self.backbone(flat).float().flatten(0, 1)
            s_m, s2_m, n_m = s_m + Z.sum(0), s2_m + (Z * Z).sum(0), n_m + Z.shape[0]
            if self.use_regional:
                R = self.regional.roi_features(flat).float().flatten(0, 1)
                s_r, s2_r, n_r = s_r + R.sum(0), s2_r + (R * R).sum(0), n_r + R.shape[0]
        mu = s_m / n_m
        self.zm_mean.copy_(mu)
        self.zm_std.copy_((s2_m / n_m - mu * mu).clamp(min=1e-6).sqrt())
        if self.use_regional:
            mu = s_r / n_r
            self.regional.r_mean.copy_(mu)
            self.regional.r_std.copy_((s2_r / n_r - mu * mu).clamp(min=1e-6).sqrt())
        self.feat_fitted.fill_(1.0)
        print(f"[rahvm] feature stats fitted on {n_m} backbone tokens"
              f"{f' and {n_r} RoI tokens' if self.use_regional else ''}", flush=True)

    def query_features(self, Z_v):
        """Eq. 8 -> Q_v (B, num_query, qdim)."""
        if self.qformer is None:
            return self.no_qformer_pool(Z_v)
        return self.qformer(Z_v)["query_output"]

    # ------------------------------------------------------------------ losses
    def itc_loss(self, Q_v, reports, device):
        """Eq. 9. Image-text contrastive with per-query max similarity (BLIP-2)."""
        if self.text_encoder is None:
            return Q_v.new_zeros(())
        tok = self.text_tokenizer(reports, padding="max_length", truncation=True,
                                  max_length=self.max_txt_len, return_tensors="pt").to(device)
        with torch.no_grad():
            t = self.text_encoder(**tok).last_hidden_state[:, 0]       # [CLS]
        t_feat = F.normalize(self.text_proj(t), dim=-1)                # (B, e)
        v_feat = F.normalize(self.vision_proj(Q_v), dim=-1)            # (B, Nq, e)

        # BLIP-2 takes the max similarity over query tokens. tau is learnable, so clamp it
        # away from 0 -- an unconstrained tau can drift negative and flip the objective.
        tau = self.temp.clamp(min=0.01, max=1.0)
        sim = torch.einsum("iqe,je->ijq", v_feat, t_feat).max(-1).values / tau
        tgt = torch.arange(sim.shape[0], device=device)
        self._itc_sim = sim.detach()                    # reused for ITM hard negatives
        return 0.5 * (F.cross_entropy(sim, tgt) + F.cross_entropy(sim.t(), tgt))

    def itm_loss(self, Z_v, Q_v, reports, device):
        """Eq. 10. Binary match classification of (image, report) pairs, as in BLIP-2.

        The queries attend to the image (cross-attention) and to the report tokens
        (bidirectional self-attention), so the pooled query output encodes the pair. Each
        image gets its matched report and one hard-negative report; each report gets one
        hard-negative image. Hard negatives are sampled in proportion to the ITC similarity,
        excluding identical reports (IU X-Ray repeats many normal reports verbatim).
        """
        if self.qformer is None or Z_v.shape[0] < 2:
            return Q_v.new_zeros(())
        B = Z_v.shape[0]
        same = torch.tensor([[a == b for b in reports] for a in reports], device=device)
        if same.all():
            return Q_v.new_zeros(())
        sim = getattr(self, "_itc_sim", None)
        w = torch.ones(B, B, device=device) if sim is None or sim.shape[0] != B else \
            sim.float().softmax(dim=1) + 1e-6
        w = w.masked_fill(same, 0)
        keep = w.sum(1) > 0
        w[~keep] = 1.0                                   # all-duplicate rows: dropped below
        neg_t = torch.multinomial(w, 1).squeeze(1)       # report negative for image i
        wt = sim.float().t().softmax(dim=1) + 1e-6 if sim is not None and sim.shape[0] == B \
            else torch.ones(B, B, device=device)
        wt = wt.masked_fill(same, 0)
        wt[~keep] = 1.0
        neg_i = torch.multinomial(wt, 1).squeeze(1)      # image negative for report i

        tok = self.qf_tokenizer(reports, padding="max_length", truncation=True,
                                max_length=self.max_txt_len, return_tensors="pt").to(device)
        ids, am = tok.input_ids, tok.attention_mask
        img = torch.cat([Z_v, Z_v, Z_v[neg_i]], dim=0)
        tid = torch.cat([ids, ids[neg_t], ids], dim=0)
        tam = torch.cat([am, am[neg_t], am], dim=0)
        q = self.qformer(img, text_ids=tid, text_mask=tam, bidirectional=True)["query_output"]
        logits = self.itm_head(q).mean(dim=1)                          # pool over queries
        labels = torch.cat([torch.ones(B, dtype=torch.long, device=device),
                            torch.zeros(2 * B, dtype=torch.long, device=device)])
        valid = torch.cat([torch.ones(B, dtype=torch.bool, device=device), keep, keep])
        return F.cross_entropy(logits[valid], labels[valid])

    def itg_loss(self, Q_v, reports, device):
        """Eq. 11. Teacher-forced report generation conditioned on the visual prefix."""
        if self.gpt2 is None:
            return Q_v.new_zeros(())
        prefix = self.gpt_prefix_norm(self.gpt_proj(Q_v))                                    # (B, Nq, n_embd)
        tok = self.gpt_tokenizer([r + self.gpt_tokenizer.eos_token for r in reports],
                                 padding="max_length", truncation=True,
                                 max_length=self.max_txt_len, return_tensors="pt").to(device)
        emb = self.gpt2.transformer.wte(tok.input_ids)
        inp = torch.cat([prefix, emb], dim=1)
        att = torch.cat([torch.ones(prefix.shape[:2], device=device, dtype=tok.attention_mask.dtype),
                         tok.attention_mask], dim=1)
        # loss on report tokens only; the visual prefix is not a prediction target
        labels = torch.cat([torch.full(prefix.shape[:2], -100, device=device, dtype=torch.long),
                            tok.input_ids.masked_fill(tok.attention_mask == 0, -100)], dim=1)
        return self.gpt2(inputs_embeds=inp, attention_mask=att, labels=labels).loss

    def forward(self, image, reports, stage="generation"):
        device = image.device
        Z_v = self.encode_image(image)
        Q_v = self.query_features(Z_v)
        out = {}
        if stage == "representation":
            out["loss_itc"] = self.itc_loss(Q_v, reports, device)
            out["loss_itm"] = self.itm_loss(Z_v, Q_v, reports, device)
            out["loss_itg"] = self.itg_loss(Q_v, reports, device)
        else:
            out["loss_itg"] = self.itg_loss(Q_v, reports, device)
        # Eq. 12 uses equal weights; `loss_weights` ({"loss_itc": w, ...}) is for the
        # sensitivity study only and defaults to 1 for every term.
        w = getattr(self, "loss_weights", None) or {}
        out["loss"] = sum(w.get(k, 1.0) * v for k, v in out.items())  # Eq. 12
        return out

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def generate(self, image, max_new_tokens=80, num_beams=3, **kw):
        """Greedy/beam report generation. Max lengths per Sec. 3.2: 80/76/90."""
        assert self.gpt2 is not None, "generation needs a GPT-2 decoder"
        Q_v = self.query_features(self.encode_image(image))
        prefix = self.gpt_prefix_norm(self.gpt_proj(Q_v))
        att = torch.ones(prefix.shape[:2], device=prefix.device, dtype=torch.long)
        ids = self.gpt2.generate(
            inputs_embeds=prefix, attention_mask=att, max_new_tokens=max_new_tokens,
            num_beams=num_beams, do_sample=False,
            pad_token_id=self.gpt_tokenizer.eos_token_id,
            eos_token_id=self.gpt_tokenizer.eos_token_id, **kw)
        return [self.gpt_tokenizer.decode(o, skip_special_tokens=True).strip() for o in ids]

    # ------------------------------------------------------------------ param groups
    def trainable_parameters(self, stage="generation"):
        """Sec. 3.2 trainable sets."""
        mods = []
        if self.qformer is not None:
            mods.append(("qformer", self.qformer))
        else:
            mods.append(("pool", self.no_qformer_pool))
        mods += [("proj_m", self.proj_m), ("fusion_norm", self.fusion_norm),
                 ("vision_proj", self.vision_proj)]
        if self.use_regional:
            mods += [("proj_r", self.proj_r), ("region_enhance", self.regional.enhance)]
        if stage == "representation":
            # Sec. 3.2: "only the Q-Former (16 queries) is trainable while the visual
            # encoders and ClinicalBERT text encoder stay frozen." The ITC/ITM projection
            # heads belong to the Q-Former in BLIP-2 and are trained with it; GPT-2 and its
            # projection are NOT -- L_ITG still reaches the Q-Former through the frozen
            # decoder, since frozen weights still propagate gradient to earlier layers.
            mods.append(("itm_head", self.itm_head))
            if self.text_encoder is not None:
                mods.append(("text_proj", self.text_proj))
        elif self.gpt2 is not None:
            # Sec. 3.2 report generation: Q-Former, the projection layer, and only the
            # GPT-2 LM head. (GPT-2 ties lm_head.weight to wte.weight, so this also
            # trains the token embedding matrix -- inherent to the architecture.)
            mods += [("gpt_proj", self.gpt_proj), ("gpt_prefix_norm", self.gpt_prefix_norm),
                     ("gpt2_lm_head", self.gpt2.lm_head)]
        seen, params = set(), []
        for _, m in mods:
            for p in m.parameters():
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        if self.temp.requires_grad and id(self.temp) not in seen:
            params.append(self.temp)
        return params

"""Q-Former: lightweight bridge between the frozen visual encoders and the language space.

Paper Sec. 2.1.4 / BLIP-2 (Li et al., 2023b):

    Q_v = QFormer(Q, Z_v)                                              (Eq. 8)

A stack of Transformer blocks with shared self-attention in which a set of learnable query
tokens Q extracts clinically relevant information from the fused visual sequence Z_v via
cross-attention. The Q-Former is initialized from BERT-base-uncased; cross-attention layers
and query embeddings are initialized randomly, and cross-attention is inserted every
``cross_attention_freq`` blocks (2, as in BLIP-2's ``init_Qformer``).

Submodule names mirror HuggingFace BERT (``attention.self.query``,
``attention.output.dense``, ``intermediate.dense``, ``output.dense``, ...) so a
bert-base-uncased state dict maps across by direct key match, with no remapping table.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BertSelfAttention(nn.Module):
    def __init__(self, hidden, heads, kv_dim=None, dropout=0.1):
        super().__init__()
        self.num_attention_heads = heads
        self.attention_head_size = hidden // heads
        self.all_head_size = hidden
        kv_dim = kv_dim or hidden
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(kv_dim, hidden)
        self.value = nn.Linear(kv_dim, hidden)
        self.dropout = nn.Dropout(dropout)

    def _shape(self, x):
        b, l, _ = x.shape
        return x.view(b, l, self.num_attention_heads, self.attention_head_size).transpose(1, 2)

    def forward(self, hidden_states, kv=None, attention_mask=None):
        kv = hidden_states if kv is None else kv
        q, k, v = self._shape(self.query(hidden_states)), self._shape(self.key(kv)), self._shape(self.value(kv))
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.attention_head_size)
        if attention_mask is not None:
            scores = scores + attention_mask
        probs = self.dropout(scores.softmax(dim=-1))
        ctx = torch.matmul(probs, v).transpose(1, 2).contiguous()
        return ctx.view(ctx.shape[0], ctx.shape[1], self.all_head_size)


class BertSelfOutput(nn.Module):
    def __init__(self, hidden, dropout=0.1):
        super().__init__()
        self.dense = nn.Linear(hidden, hidden)
        self.LayerNorm = nn.LayerNorm(hidden, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, input_tensor):
        return self.LayerNorm(self.dropout(self.dense(hidden_states)) + input_tensor)


class BertAttention(nn.Module):
    def __init__(self, hidden, heads, kv_dim=None, dropout=0.1):
        super().__init__()
        self.self = BertSelfAttention(hidden, heads, kv_dim, dropout)
        self.output = BertSelfOutput(hidden, dropout)

    def forward(self, hidden_states, kv=None, attention_mask=None):
        return self.output(self.self(hidden_states, kv, attention_mask), hidden_states)


class BertIntermediate(nn.Module):
    def __init__(self, hidden, inter):
        super().__init__()
        self.dense = nn.Linear(hidden, inter)

    def forward(self, x):
        return F.gelu(self.dense(x))


class BertOutput(nn.Module):
    def __init__(self, hidden, inter, dropout=0.1):
        super().__init__()
        self.dense = nn.Linear(inter, hidden)
        self.LayerNorm = nn.LayerNorm(hidden, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, input_tensor):
        return self.LayerNorm(self.dropout(self.dense(hidden_states)) + input_tensor)


class QFormerLayer(nn.Module):
    def __init__(self, hidden, heads, inter, kv_dim, with_cross=False, dropout=0.1):
        super().__init__()
        self.attention = BertAttention(hidden, heads, dropout=dropout)
        self.with_cross = with_cross
        if with_cross:
            self.crossattention = BertAttention(hidden, heads, kv_dim=kv_dim, dropout=dropout)
        self.intermediate = BertIntermediate(hidden, inter)
        self.output = BertOutput(hidden, inter, dropout)

    def forward(self, x, vis=None, self_mask=None, n_query=None):
        x = self.attention(x, attention_mask=self_mask)
        if self.with_cross and vis is not None:
            # Only the query tokens attend to the image, exactly as in BLIP-2.
            nq = n_query if n_query is not None else x.shape[1]
            q = self.crossattention(x[:, :nq], kv=vis)
            x = torch.cat([q, x[:, nq:]], dim=1) if nq < x.shape[1] else q
        return self.output(self.intermediate(x), x)


class QFormer(nn.Module):
    """Learnable queries + BERT stack with periodic cross-attention into Z_v."""

    def __init__(self, num_query_token=32, vision_width=512, hidden=768, heads=12,
                 inter=3072, num_layers=12, cross_attention_freq=2, dropout=0.1,
                 vocab_size=30522, max_text_len=128):
        super().__init__()
        self.hidden, self.num_query_token = hidden, num_query_token
        self.query_tokens = nn.Parameter(torch.zeros(1, num_query_token, hidden))
        self.query_tokens.data.normal_(mean=0.0, std=0.02)
        self.layernorm_q = nn.LayerNorm(hidden, eps=1e-12)

        self.layers = nn.ModuleList([
            QFormerLayer(hidden, heads, inter, vision_width,
                         with_cross=(i % cross_attention_freq == 0), dropout=dropout)
            for i in range(num_layers)
        ])
        # text side (used for the ITG objective when the Q-Former acts as a text decoder)
        self.word_embeddings = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.position_embeddings = nn.Embedding(max_text_len, hidden)
        self.emb_LayerNorm = nn.LayerNorm(hidden, eps=1e-12)
        self.emb_dropout = nn.Dropout(dropout)

    def embed_text(self, input_ids):
        pos = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        e = self.word_embeddings(input_ids) + self.position_embeddings(pos)
        return self.emb_dropout(self.emb_LayerNorm(e))

    def forward(self, vis, text_ids=None, text_mask=None, causal_text=False,
                bidirectional=False):
        """vis: (B, L_v, vision_width). Returns dict with query features Q_v (and text feats).

        bidirectional=True is BLIP-2's ITM mask: queries and text attend to each other, so
        the query outputs carry the image-text interaction the ITM head classifies.
        """
        B = vis.shape[0]
        q = self.layernorm_q(self.query_tokens.expand(B, -1, -1))
        nq = q.shape[1]

        if text_ids is None:
            x, mask = q, None
        else:
            t = self.embed_text(text_ids)
            x = torch.cat([q, t], dim=1)
            mask = self._build_mask(nq, text_ids, text_mask, causal_text, bidirectional)

        for layer in self.layers:
            x = layer(x, vis=vis, self_mask=mask, n_query=nq)
        out = {"query_output": x[:, :nq]}
        if text_ids is not None:
            out["text_output"] = x[:, nq:]
        return out

    @staticmethod
    def _build_mask(nq, text_ids, text_mask, causal_text, bidirectional=False):
        """Additive (B, 1, L, L) mask. Queries attend to queries only (plus text when
        bidirectional); text attends to queries plus (causally, when generating) the text
        prefix."""
        B, T = text_ids.shape
        L = nq + T
        dev = text_ids.device
        allow = torch.zeros(B, L, L, device=dev, dtype=torch.bool)
        allow[:, :nq, :nq] = True                       # query <-> query
        if bidirectional:
            allow[:, :nq, nq:] = True                   # query -> text (ITM)
        allow[:, nq:, :nq] = True                       # text -> query (visual prefix)
        tt = torch.ones(T, T, device=dev, dtype=torch.bool)
        tt = tt.tril() if causal_text else tt
        allow[:, nq:, nq:] = tt
        if text_mask is not None:                       # honour padding
            pad = text_mask.bool()
            allow[:, :, nq:] &= pad[:, None, :]
        return torch.zeros_like(allow, dtype=torch.float32).masked_fill(~allow, float("-inf")).unsqueeze(1)


def load_bert_into_qformer(qformer: QFormer, bert_dir: str, verbose=True):
    """Initialize the Q-Former from bert-base-uncased.

    Self-attention and FFN weights transfer by key match; cross-attention blocks and the
    query embeddings stay randomly initialized, as the paper specifies.
    """
    from transformers import BertModel

    bert = BertModel.from_pretrained(bert_dir)
    bsd = bert.state_dict()
    tgt = qformer.state_dict()
    new, hit = {}, 0
    for k in tgt:
        src = None
        if k.startswith("layers."):
            i, rest = k[len("layers."):].split(".", 1)
            if not rest.startswith("crossattention"):
                src = f"encoder.layer.{i}.{rest}"
        elif k == "word_embeddings.weight":
            src = "embeddings.word_embeddings.weight"
        elif k == "position_embeddings.weight":
            src = "embeddings.position_embeddings.weight"
        elif k.startswith("emb_LayerNorm."):
            src = "embeddings.LayerNorm." + k.split(".", 1)[1]
        if src and src in bsd and bsd[src].shape == tgt[k].shape:
            new[k] = bsd[src]
            hit += 1
        elif src and src in bsd and k == "position_embeddings.weight":
            new[k] = bsd[src][: tgt[k].shape[0]]       # truncate 512 -> max_text_len
            hit += 1
    qformer.load_state_dict(new, strict=False)
    if verbose:
        xattn = sum(1 for k in tgt if "crossattention" in k)
        print(f"[Q-Former] BERT-init {hit}/{len(tgt)} tensors "
              f"({xattn} cross-attention + query tokens left random, per BLIP-2)")
    return qformer

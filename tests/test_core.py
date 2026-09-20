"""Correctness tests for the RA-HVM core: Hilbert ordering, selective scan, causality."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rahvm.models.ho_vmamba import HOVMamba, ho_vmamba_base          # noqa: E402
from rahvm.models.selective_scan import (selective_scan_chunked,      # noqa: E402
                                         selective_scan_ref)
from rahvm.utils.hilbert import order_index, reorder_tokens, restore_tokens  # noqa: E402


# ------------------------------------------------------------------ Hilbert ordering
@pytest.mark.parametrize("order", ["hilbert", "raster", "zorder", "random"])
@pytest.mark.parametrize("hw", [(14, 14), (12, 12), (7, 11), (16, 16)])
def test_ordering_is_a_bijection(order, hw):
    h, w = hw
    perm, inv = order_index(order, h, w)
    assert sorted(perm.tolist()) == list(range(h * w))
    assert torch.equal(perm[inv], torch.arange(h * w))


def test_hilbert_is_locality_preserving():
    """Every Hilbert step moves to a 4-neighbour; other orders do not."""
    def mean_step(order, h=14, w=14):
        perm, _ = order_index(order, h, w)
        c = [(int(v) % w, int(v) // w) for v in perm]
        return sum(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(c, c[1:])) / (len(c) - 1)

    assert mean_step("hilbert") == pytest.approx(1.0)
    assert mean_step("raster") > 1.5
    assert mean_step("zorder") > 1.5
    assert mean_step("random") > 5.0


def test_reorder_roundtrip():
    x = torch.randn(2, 196, 8)
    y, inv = reorder_tokens(x, "hilbert")
    assert torch.equal(restore_tokens(y, inv), x)


# ------------------------------------------------------------------ selective scan
@pytest.mark.parametrize("scale", [0.5, 5.0, 20.0])
def test_chunked_scan_matches_reference(scale):
    """Large `scale` drives cumsum very negative -- the case that overflowed the naive
    cumprod formulation with real pretrained weights."""
    torch.manual_seed(0)
    b, d, l, n = 2, 32, 196, 16
    u = torch.randn(b, d, l)
    delta = torch.randn(b, d, l) * scale
    A = -torch.rand(d, n) - 0.5
    B = torch.randn(b, n, l)
    C = torch.randn(b, n, l)
    D = torch.randn(d)
    bias = torch.randn(d) * 0.1

    ref = selective_scan_ref(u, delta, A, B, C, D, bias)
    got = selective_scan_chunked(u, delta, A, B, C, D, bias)
    assert torch.isfinite(got).all()
    assert (ref - got).abs().max() / ref.abs().max() < 1e-4


def test_scan_is_causal():
    """Changing u at step k must not change outputs before k."""
    torch.manual_seed(0)
    b, d, l, n = 1, 8, 64, 16
    u = torch.randn(b, d, l)
    delta, A = torch.randn(b, d, l), -torch.rand(d, n) - 0.5
    B, C = torch.randn(b, n, l), torch.randn(b, n, l)
    y1 = selective_scan_chunked(u, delta, A, B, C)
    u2 = u.clone()
    u2[..., 40:] += 10.0
    y2 = selective_scan_chunked(u2, delta, A, B, C)
    assert torch.allclose(y1[..., :40], y2[..., :40], atol=1e-5)
    assert not torch.allclose(y1[..., 40:], y2[..., 40:])


def test_scan_gradients_flow():
    u = torch.randn(1, 8, 32, requires_grad=True)
    delta, A = torch.randn(1, 8, 32), -torch.rand(8, 16) - 0.5
    B, C = torch.randn(1, 16, 32), torch.randn(1, 16, 32)
    selective_scan_chunked(u, delta, A, B, C).sum().backward()
    assert torch.isfinite(u.grad).all() and u.grad.abs().sum() > 0


# ------------------------------------------------------------------ backbone
def test_backbone_shapes():
    m = HOVMamba(embed_dim=64, depth=2).eval()
    with torch.no_grad():
        y = m(torch.randn(2, 3, 224, 224))
    assert y.shape == (2, 196, 64)


def test_backbone_is_causal_along_hilbert_order():
    """The whole stack must be causal, otherwise the Eq.1/Eq.2 AR objective leaks."""
    torch.manual_seed(0)
    m = HOVMamba(embed_dim=32, depth=2).eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        t, _ = m.embed(x)
        h1 = t.clone()
        for blk in m.layers:
            h1 = blk(h1)
        t2 = t.clone()
        t2[:, 100:] += 5.0                      # perturb the tail of the sequence
        h2 = t2
        for blk in m.layers:
            h2 = blk(h2)
    assert torch.allclose(h1[:, :100], h2[:, :100], atol=1e-4)
    assert not torch.allclose(h1[:, 100:], h2[:, 100:], atol=1e-4)


def test_restore_inverts_hilbert_order():
    m = HOVMamba(embed_dim=32, depth=1).eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        seq = m(x, restore=False)
        grid = m(x, restore=True)
    perm, _ = m.order(seq.device)
    assert torch.allclose(grid.index_select(1, perm), seq)


# ------------------------------------------------------------------ stage 1
def test_ar_loss_decreases_on_one_batch():
    from rahvm.models.stage1_ar import HOVMambaAR
    torch.manual_seed(0)
    model = HOVMambaAR(ho_vmamba_base.__wrapped__(embed_dim=64, depth=2)
                       if hasattr(ho_vmamba_base, "__wrapped__")
                       else HOVMamba(embed_dim=64, depth=2), target="pixel", mask_ratio=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(2, 3, 224, 224)
    first = None
    for _ in range(12):
        loss = model(x)["loss"]
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < first


# ------------------------------------------------------------------ wiring
def test_gradients_reach_both_visual_branches():
    """The ITG loss must move the global AND regional pathways.

    A silently disconnected branch (a stray detach, a no_grad that is too wide) would leave
    the decoder to learn the language prior alone -- which looks exactly like the mode
    collapse an undertrained captioner shows, so it is easy to misdiagnose as a data problem.
    """
    import torch.nn as nn
    from rahvm.models.rahvm import RAHVM

    torch.manual_seed(0)

    class _Stub(nn.Module):                       # stands in for the frozen detector branch
        def __init__(self, m=4, D=16):
            super().__init__()
            self.m, self.D, self.out_dim = m, D, 2 * D
            self.enhance = nn.Linear(D, 2 * D)
            self.proj = nn.Conv2d(3, D, 32, 32)

        def forward(self, images, return_boxes=False):
            r = self.proj(images).flatten(2).transpose(1, 2)[:, : self.m]
            return self.enhance(r)

    model = RAHVM(HOVMamba(embed_dim=32, depth=1), _Stub(), num_query_token=4,
                  fusion_width=16, embed_dim=8, max_txt_len=8)
    model.train()
    Z_v = model.encode_image(torch.randn(2, 1, 3, 224, 224))
    Q_v = model.query_features(Z_v)
    Q_v.sum().backward()

    for name, p in [("proj_m", model.proj_m.weight), ("proj_r", model.proj_r.weight),
                    ("query_tokens", model.qformer.query_tokens),
                    ("region_enhance", model.regional.enhance.weight)]:
        assert p.grad is not None, f"{name} received no gradient"
        assert torch.isfinite(p.grad).all(), f"{name} gradient not finite"
        assert p.grad.abs().sum() > 0, f"{name} gradient is all zero"


def test_frozen_backbone_gets_no_gradient():
    """freeze_backbone must actually stop gradient, or stage 2/3 silently trains 80M+ params."""
    from rahvm.models.rahvm import RAHVM
    model = RAHVM(HOVMamba(embed_dim=32, depth=1), None, num_query_token=4,
                  fusion_width=16, embed_dim=8, max_txt_len=8, use_regional=False)
    model.train()
    model.query_features(model.encode_image(torch.randn(1, 1, 3, 224, 224))).sum().backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert model.proj_m.weight.grad is not None


def test_stage_trainable_sets_match_paper_sec32():
    """Sec. 3.2: representation trains only the Q-Former side; generation adds the
    projection layer and the GPT-2 LM head. GPT-2 must NOT be trainable in phase 1."""
    import torch.nn as nn
    from rahvm.models.rahvm import RAHVM

    model = RAHVM(HOVMamba(embed_dim=32, depth=1), None, num_query_token=4,
                  fusion_width=16, embed_dim=8, max_txt_len=8, use_regional=False)
    model.gpt2 = nn.Module()                      # stand-in with a trainable "lm_head"
    model.gpt2.lm_head = nn.Linear(8, 8)
    model.gpt_proj = nn.Linear(16, 8)
    model.gpt_prefix_norm = nn.LayerNorm(8)       # created alongside gpt_proj in __init__

    rep = {id(p) for p in model.trainable_parameters("representation")}
    gen = {id(p) for p in model.trainable_parameters("generation")}
    gpt = {id(p) for p in (list(model.gpt2.lm_head.parameters())
                           + list(model.gpt_proj.parameters())
                           + list(model.gpt_prefix_norm.parameters()))}

    assert not (rep & gpt), "representation stage must not train GPT-2 or its projection"
    assert gpt <= gen, "generation stage must train the projection layer and the LM head"

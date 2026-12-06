"""Contract, numerical, MTP replay, compiler, CUDA Graph, and zero-spill tests for GDN & gates."""

from __future__ import annotations

import re
import sys

import pytest
import torch
import triton
from _nvidia_resources import compile_with_spill_stores
from torch._dynamo.testing import CompileCounterWithBackend
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from piper_kernels import gated_delta_net, softplus_decay_gates
from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops._recurrent import triton_gdn
from piper_kernels.ops._recurrent.reference import (
    gated_delta_net_reference,
    softplus_decay_gates_reference,
)

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
_HIP = pytest.mark.skipif(sys.platform != "linux", reason="HIP compiler is Linux-only")

_DEVICES = [
    pytest.param("cuda", marks=[pytest.mark.gpu, _gpu]),
]


def _make_inputs(
    batch: int,
    seq_len: int,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
    *,
    device: str,
    dtype: torch.dtype,
    with_g: bool = True,
    seed: int = 701,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((batch, seq_len, h_k, d_k), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    k = torch.randn((batch, seq_len, h_k, d_k), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    v = torch.randn((batch, seq_len, h_v, d_v), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    g = (
        (
            -torch.nn.functional.softplus(torch.randn((batch, seq_len, h_v), generator=gen)) * 0.25
        ).to(device=device, dtype=torch.float32)
        if with_g
        else None
    )
    beta = torch.sigmoid(torch.randn((batch, seq_len, h_v), generator=gen)).to(
        device=device, dtype=torch.float32
    )
    return q, k, v, g, beta


def _gdn_tol(dtype: torch.dtype, state_dtype: torch.dtype = torch.float32) -> tuple[float, float]:
    if dtype is torch.bfloat16 or state_dtype is torch.bfloat16:
        return 3e-2, 3e-2
    if dtype is torch.float16 or state_dtype is torch.float16:
        return 1e-2, 1e-2
    return 1e-4, 1e-4


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    ("h_k", "h_v", "d_k", "d_v", "with_g", "use_l2norm"),
    [
        pytest.param(2, 6, 128, 128, True, True, id="qwen4-gqa3-d128"),
        pytest.param(2, 4, 64, 64, True, True, id="gqa2-d64"),
        pytest.param(2, 2, 48, 96, True, True, id="nonpow2-asym-48x96"),
        pytest.param(2, 4, 96, 80, True, True, id="nonpow2-k96-v80"),
        pytest.param(2, 4, 64, 160, False, True, id="plain-deltanet-nog-d160"),
        pytest.param(2, 2, 64, 64, True, False, id="no-l2norm"),
    ],
)
@pytest.mark.parametrize("seq_len", [1, 4, 16, 63, 64, 65, 137])
def test_gated_delta_net_matches_reference(
    device: str,
    dtype: torch.dtype,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
    with_g: bool,
    use_l2norm: bool,
    seq_len: int,
) -> None:
    q, k, v, g, beta = _make_inputs(
        2,
        seq_len,
        h_k,
        h_v,
        d_k,
        d_v,
        device=device,
        dtype=dtype,
        with_g=with_g,
        seed=710 + seq_len + d_k + d_v,
    )
    if not use_l2norm:
        # Keep unnormalized keys well-conditioned for WY inversion parity.
        k = k * (d_k**-0.5)
    state_init = torch.randn((2, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.2
    state_actual = state_init.clone()
    state_ref = state_init.clone()

    with torch.inference_mode():
        actual = gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            use_qk_l2norm=use_l2norm,
            state=state_actual,
            commit=True,
        )
        expected = gated_delta_net_reference(
            q,
            k,
            v,
            g,
            beta,
            use_qk_l2norm=use_l2norm,
            state=state_ref,
            commit=True,
        )
    rtol, atol = _gdn_tol(dtype)
    assert actual.dtype is dtype
    assert actual.device == q.device
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(state_actual, state_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("seq_len", [4, 70])
def test_gated_delta_net_state_dtypes_and_readonly_commit_false(
    device: str,
    state_dtype: torch.dtype,
    seq_len: int,
) -> None:
    q, k, v, g, beta = _make_inputs(
        2, seq_len, 2, 4, 64, 64, device=device, dtype=torch.bfloat16, seed=730 + seq_len
    )
    state = (torch.randn((2, 4, 64, 64), device=device, dtype=torch.float32) * 0.2).to(state_dtype)
    state_before = state.clone()
    state_ref = state.clone()

    with torch.inference_mode():
        # Read-only verify leaves caller state bitwise untouched.
        out_ro = gated_delta_net(q, k, v, g, beta, state=state, commit=False)
        assert torch.equal(state, state_before)
        ref_ro = gated_delta_net_reference(q, k, v, g, beta, state=state_ref, commit=False)
        rtol, atol = _gdn_tol(torch.bfloat16, state_dtype)
        torch.testing.assert_close(out_ro, ref_ro, rtol=rtol, atol=atol)

        # Committing call matches reference state in state_dtype.
        out_c = gated_delta_net(q, k, v, g, beta, state=state, commit=True)
        ref_c = gated_delta_net_reference(q, k, v, g, beta, state=state_ref, commit=True)
        torch.testing.assert_close(out_c, ref_c, rtol=rtol, atol=atol)
        torch.testing.assert_close(state, state_ref, rtol=rtol, atol=atol)

    # Wide D_k > 128 exercises the fused recurrent path even when T >= 16.
    if state_dtype is torch.float32 and seq_len == 70:
        qw, kw, vw, gw, bw = _make_inputs(
            1, 20, 2, 4, 160, 64, device=device, dtype=torch.bfloat16, seed=745
        )
        sw = torch.zeros((1, 4, 160, 64), device=device, dtype=torch.float32)
        sw_ref = sw.clone()
        with torch.inference_mode():
            ow = gated_delta_net(qw, kw, vw, gw, bw, state=sw, commit=True)
            ow_ref = gated_delta_net_reference(qw, kw, vw, gw, bw, state=sw_ref, commit=True)
        torch.testing.assert_close(ow, ow_ref, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(sw, sw_ref, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("with_g", [True, False])
@pytest.mark.parametrize("verify_len", [4, 20])
def test_gated_delta_net_mtp_speculative_verify_and_pending_replay(
    device: str,
    with_g: bool,
    verify_len: int,
) -> None:
    """Verify chunked prefill + multi-step MTP verify/replay matches ground-truth sequence."""
    batch, h_k, h_v, d_k, d_v = 3, 2, 6, 64, 64
    prefill_len = 67
    draft1_len = 4
    # Row 0 accepts 2 of 4 drafts; Row 1 rejects all (0); Row 2 accepts all (4).
    accepted_counts = [2, 0, 4]
    total_max = prefill_len + draft1_len + verify_len
    q_all, k_all, v_all, g_all, b_all = _make_inputs(
        batch,
        total_max,
        h_k,
        h_v,
        d_k,
        d_v,
        device=device,
        dtype=torch.float32,
        with_g=with_g,
        seed=750 + verify_len,
    )

    state = torch.zeros((batch, h_v, d_k, d_v), device=device, dtype=torch.float32)
    with torch.inference_mode():
        # Step 1: Prefill and commit.
        y_pre = gated_delta_net(
            q_all[:, :prefill_len],
            k_all[:, :prefill_len],
            v_all[:, :prefill_len],
            g_all[:, :prefill_len] if g_all is not None else None,
            b_all[:, :prefill_len],
            state=state,
            commit=True,
        )
        state_after_pre = state.clone()

        # Step 2: Speculative verify draft1 (commit=False) -> state bitwise untouched.
        d1_slice = slice(prefill_len, prefill_len + draft1_len)
        _ = gated_delta_net(
            q_all[:, d1_slice],
            k_all[:, d1_slice],
            v_all[:, d1_slice],
            g_all[:, d1_slice] if g_all is not None else None,
            b_all[:, d1_slice],
            state=state,
            commit=False,
        )
        assert torch.equal(state, state_after_pre)

        # Step 3: Replay accepted draft1 prefix while keeping draft2 uncommitted.
        d2_slice = slice(prefill_len + draft1_len, prefill_len + draft1_len + verify_len)
        p_len = torch.tensor(accepted_counts, device=device, dtype=torch.int32)
        y_d2 = gated_delta_net(
            q_all[:, d2_slice],
            k_all[:, d2_slice],
            v_all[:, d2_slice],
            g_all[:, d2_slice] if g_all is not None else None,
            b_all[:, d2_slice],
            state=state,
            pending_key=k_all[:, d1_slice],
            pending_value=v_all[:, d1_slice],
            pending_g=g_all[:, d1_slice] if g_all is not None else None,
            pending_beta=b_all[:, d1_slice],
            pending_len=p_len,
            commit=False,
        )

        # Compare each row against uninterrupted reference on [prefill, draft1[:acc], draft2].
        for b in range(batch):
            acc = accepted_counts[b]
            q_seq = torch.cat(
                (
                    q_all[b : b + 1, :prefill_len],
                    q_all[b : b + 1, d1_slice][:, :acc],
                    q_all[b : b + 1, d2_slice],
                ),
                dim=1,
            )
            k_seq = torch.cat(
                (
                    k_all[b : b + 1, :prefill_len],
                    k_all[b : b + 1, d1_slice][:, :acc],
                    k_all[b : b + 1, d2_slice],
                ),
                dim=1,
            )
            v_seq = torch.cat(
                (
                    v_all[b : b + 1, :prefill_len],
                    v_all[b : b + 1, d1_slice][:, :acc],
                    v_all[b : b + 1, d2_slice],
                ),
                dim=1,
            )
            g_seq = (
                torch.cat(
                    (
                        g_all[b : b + 1, :prefill_len],
                        g_all[b : b + 1, d1_slice][:, :acc],
                        g_all[b : b + 1, d2_slice],
                    ),
                    dim=1,
                )
                if g_all is not None
                else None
            )
            b_seq = torch.cat(
                (
                    b_all[b : b + 1, :prefill_len],
                    b_all[b : b + 1, d1_slice][:, :acc],
                    b_all[b : b + 1, d2_slice],
                ),
                dim=1,
            )

            ref_state_committed = torch.zeros(
                (1, h_v, d_k, d_v), device=device, dtype=torch.float32
            )
            ref_pre_acc = gated_delta_net_reference(
                q_seq[:, : prefill_len + acc],
                k_seq[:, : prefill_len + acc],
                v_seq[:, : prefill_len + acc],
                g_seq[:, : prefill_len + acc] if g_seq is not None else None,
                b_seq[:, : prefill_len + acc],
                state=ref_state_committed,
                commit=True,
            )
            torch.testing.assert_close(
                y_pre[b : b + 1], ref_pre_acc[:, :prefill_len], rtol=1e-4, atol=1e-4
            )
            # Committed state must include ONLY prefill + draft1[:acc], never draft2.
            torch.testing.assert_close(state[b : b + 1], ref_state_committed, rtol=1e-4, atol=1e-4)

            ref_d2 = gated_delta_net_reference(
                q_all[b : b + 1, d2_slice],
                k_all[b : b + 1, d2_slice],
                v_all[b : b + 1, d2_slice],
                g_all[b : b + 1, d2_slice] if g_all is not None else None,
                b_all[b : b + 1, d2_slice],
                state=ref_state_committed.clone(),
                commit=False,
            )
            torch.testing.assert_close(y_d2[b : b + 1], ref_d2, rtol=1e-4, atol=1e-4)

        # Standalone T=0 commit of pending tokens + pending_cap=0 / state=None edges.
        empty_q = torch.empty((batch, 0, h_k, d_k), device=device, dtype=torch.float32)
        empty_k = torch.empty((batch, 0, h_k, d_k), device=device, dtype=torch.float32)
        empty_v = torch.empty((batch, 0, h_v, d_v), device=device, dtype=torch.float32)
        empty_g = (
            torch.empty((batch, 0, h_v), device=device, dtype=torch.float32) if with_g else None
        )
        empty_b = torch.empty((batch, 0, h_v), device=device, dtype=torch.float32)
        st_zero_a = state.clone()
        st_zero_r = state.clone()
        y_empty = gated_delta_net(
            empty_q,
            empty_k,
            empty_v,
            empty_g,
            empty_b,
            state=st_zero_a,
            pending_key=k_all[:, d1_slice],
            pending_value=v_all[:, d1_slice],
            pending_g=g_all[:, d1_slice] if g_all is not None else None,
            pending_beta=b_all[:, d1_slice],
            pending_len=p_len,
            commit=False,
        )
        assert y_empty.shape == (batch, 0, h_v, d_v)
        gated_delta_net_reference(
            empty_q,
            empty_k,
            empty_v,
            empty_g,
            empty_b,
            state=st_zero_r,
            pending_key=k_all[:, d1_slice],
            pending_value=v_all[:, d1_slice],
            pending_g=g_all[:, d1_slice] if g_all is not None else None,
            pending_beta=b_all[:, d1_slice],
            pending_len=p_len,
            commit=False,
        )
        torch.testing.assert_close(st_zero_a, st_zero_r, rtol=1e-4, atol=1e-4)

        # state=None with pending replay on both recurrent & chunked regimes.
        y_stateless = gated_delta_net(
            q_all[:, d2_slice],
            k_all[:, d2_slice],
            v_all[:, d2_slice],
            g_all[:, d2_slice] if g_all is not None else None,
            b_all[:, d2_slice],
            state=None,
            pending_key=k_all[:, d1_slice],
            pending_value=v_all[:, d1_slice],
            pending_g=g_all[:, d1_slice] if g_all is not None else None,
            pending_beta=b_all[:, d1_slice],
            pending_len=p_len,
            commit=False,
        )
        y_stateless_ref = gated_delta_net_reference(
            q_all[:, d2_slice],
            k_all[:, d2_slice],
            v_all[:, d2_slice],
            g_all[:, d2_slice] if g_all is not None else None,
            b_all[:, d2_slice],
            state=None,
            pending_key=k_all[:, d1_slice],
            pending_value=v_all[:, d1_slice],
            pending_g=g_all[:, d1_slice] if g_all is not None else None,
            pending_beta=b_all[:, d1_slice],
            pending_len=p_len,
            commit=False,
        )
        torch.testing.assert_close(y_stateless, y_stateless_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("seq_len", [1, 4, 33])
def test_gated_delta_net_packed_strided_qkv_and_state_indices_guards(
    device: str,
    seq_len: int,
) -> None:
    batch, h_k, h_v, d_k, d_v = 4, 2, 4, 64, 64
    num_slots = 6
    torch.manual_seed(770 + seq_len)

    # Zero-copy non-contiguous views sliced from a single packed QKV projection [B, T, C_total].
    packed_qkv = torch.randn(
        batch, max(seq_len, 2), (2 * h_k * d_k + h_v * d_v), device=device, dtype=torch.bfloat16
    )[:, :seq_len, :]
    q_end = h_k * d_k
    k_end = 2 * h_k * d_k
    q = packed_qkv[..., :q_end].view(batch, seq_len, h_k, d_k)
    k = packed_qkv[..., q_end:k_end].view(batch, seq_len, h_k, d_k)
    v = packed_qkv[..., k_end:].view(batch, seq_len, h_v, d_v)
    assert not q.is_contiguous()
    assert not v.is_contiguous()

    # Non-contiguous packed gates [B, T, 2 * H_v].
    packed_ab = torch.randn(batch, seq_len, 2 * h_v, device=device, dtype=torch.bfloat16)
    a_log = torch.randn(h_v, device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(h_v, device=device, dtype=torch.float32) * 0.1
    with torch.inference_mode():
        g, beta = softplus_decay_gates(packed_ab[..., :h_v], packed_ab[..., h_v:], a_log, dt_bias)

    state_pool = torch.randn((num_slots, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.1
    state_ref = state_pool.clone()
    guard_before = state_pool[[0, 2, 4]].clone()
    # Mix valid slots (3, 1), negative (-1), and out-of-range (99) guard indices.
    indices = torch.tensor([3, -1, 1, 99], device=device, dtype=torch.int32)

    with torch.inference_mode():
        actual = gated_delta_net(q, k, v, g, beta, state=state_pool, state_indices=indices)
        expected = gated_delta_net_reference(
            q, k, v, g, beta, state=state_ref, state_indices=indices
        )
    torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(state_pool, state_ref, rtol=3e-2, atol=3e-2)
    assert torch.equal(state_pool[[0, 2, 4]], guard_before)

    # 0-slot state pool and 0-cap pending buffers.
    empty_pool = torch.empty((0, h_v, d_k, d_v), device=device, dtype=torch.float32)
    empty_pk = torch.empty((batch, 0, h_k, d_k), device=device, dtype=torch.bfloat16)
    empty_pv = torch.empty((batch, 0, h_v, d_v), device=device, dtype=torch.bfloat16)
    empty_pg = torch.empty((batch, 0, h_v), device=device, dtype=torch.float32)
    empty_pb = torch.empty((batch, 0, h_v), device=device, dtype=torch.float32)
    p_len = torch.zeros((batch,), device=device, dtype=torch.int32)
    with torch.inference_mode():
        actual_0 = gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            state=empty_pool,
            state_indices=indices,
            pending_key=empty_pk,
            pending_value=empty_pv,
            pending_g=empty_pg,
            pending_beta=empty_pb,
            pending_len=p_len,
        )
        expected_0 = gated_delta_net_reference(
            q,
            k,
            v,
            g,
            beta,
            state=empty_pool,
            state_indices=indices,
            pending_key=empty_pk,
            pending_value=empty_pv,
            pending_g=empty_pg,
            pending_beta=empty_pb,
            pending_len=p_len,
        )
    torch.testing.assert_close(actual_0, expected_0, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_net_pending_replay_preserves_invalid_slot_outputs_for_long_seq(
    device: str,
) -> None:
    """Out-of-range state_indices still retain pending replay for outputs when seq_len >= 16."""
    batch, seq_len, h_k, h_v, d_k, d_v = 3, 20, 2, 4, 32, 32
    q, k, v, g, beta = _make_inputs(
        batch, seq_len, h_k, h_v, d_k, d_v, device=device, dtype=torch.float32, seed=781
    )
    _, pk, pv, pg, pb = _make_inputs(
        batch, 3, h_k, h_v, d_k, d_v, device=device, dtype=torch.float32, seed=782
    )
    p_len = torch.tensor([2, 3, 1], device=device, dtype=torch.int32)
    state_pool = torch.randn((4, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.1
    state_ref = state_pool.clone()
    guard_before = state_pool[[0, 2, 3]].clone()
    indices = torch.tensor([-1, 1, 99], device=device, dtype=torch.int32)

    with torch.inference_mode():
        actual = gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            state=state_pool,
            state_indices=indices,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=p_len,
            commit=False,
        )
        expected = gated_delta_net_reference(
            q,
            k,
            v,
            g,
            beta,
            state=state_ref,
            state_indices=indices,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=p_len,
            commit=False,
        )
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(state_pool, state_ref, rtol=1e-4, atol=1e-4)
    assert torch.equal(state_pool[[0, 2, 3]], guard_before)

    # Large negative hard-reset gate (g=-1e8) preserves subsequent local decay in chunked prefill.
    q_r = torch.ones((1, 16, 1, 16), device=device, dtype=torch.float32)
    k_r = torch.ones((1, 16, 1, 16), device=device, dtype=torch.float32) * (16**-0.5)
    v_r = torch.ones((1, 16, 1, 16), device=device, dtype=torch.float32)
    b_r = torch.full((1, 16, 1), 0.5, device=device, dtype=torch.float32)
    g_r = torch.full((1, 16, 1), -1.0, device=device, dtype=torch.float32)
    g_r[:, 0, :] = -1e8
    with torch.inference_mode():
        o_r = gated_delta_net(q_r, k_r, v_r, g_r, b_r, use_qk_l2norm=False, scale=1.0)
        o_r_ref = gated_delta_net_reference(q_r, k_r, v_r, g_r, b_r, use_qk_l2norm=False, scale=1.0)
    torch.testing.assert_close(o_r, o_r_ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_gated_delta_net_chunked_strong_decay_and_adversarial_keys(
    device: str,
    dtype: torch.dtype,
) -> None:
    """Cover strong negative decay (FP16 exp(G) range) and all-positive keys (WY inverse)."""
    # 1. Strong negative decay across chunks (verifies BF16 pre-decay vs FP16 post-decay parity).
    q, k, v, _, beta = _make_inputs(2, 70, 2, 4, 128, 128, device=device, dtype=dtype, seed=785)
    g_strong = torch.full((2, 70, 4), -0.6, device=device, dtype=torch.float32)
    state_init = torch.randn((2, 4, 128, 128), device=device, dtype=torch.float32) * 0.25
    st_act = state_init.clone()
    st_ref = state_init.clone()
    with torch.inference_mode():
        out_act = gated_delta_net(q, k, v, g_strong, beta, state=st_act, commit=True)
        out_ref = gated_delta_net_reference(q, k, v, g_strong, beta, state=st_ref, commit=True)
    rtol, atol = _gdn_tol(dtype)
    torch.testing.assert_close(out_act, out_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(st_act, st_ref, rtol=rtol, atol=atol)

    # 2. Adversarial all-positive L2-normalized keys with beta=1 and no decay (stresses solve_tril).
    gen = torch.Generator(device="cpu").manual_seed(786)
    q_pos = torch.rand((1, 64, 2, 128), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    k_pos = torch.rand((1, 64, 2, 128), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    v_pos = torch.randn((1, 64, 4, 128), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    b_one = torch.ones((1, 64, 4), device=device, dtype=torch.float32)
    with torch.inference_mode():
        o_pos = gated_delta_net(q_pos, k_pos, v_pos, None, b_one, use_qk_l2norm=True)
        o_pos_ref = gated_delta_net_reference(q_pos, k_pos, v_pos, None, b_one, use_qk_l2norm=True)
    torch.testing.assert_close(o_pos, o_pos_ref, rtol=rtol, atol=atol)

    # 3. FP16 large canceling WY residual: U overflows FP16 (-73728) before u - ws (-57344) cancels.
    if dtype is torch.float16:
        q_c = torch.zeros((1, 16, 1, 16), device=device, dtype=torch.float16)
        q_c[:, :, :, 0] = 1.0
        k_c = torch.zeros((1, 16, 1, 16), device=device, dtype=torch.float16)
        k_c[0, 0, 0, 0] = 1.0
        k_c[0, 1, 0, 0] = 0.5
        k_c[0, 1, 0, 1] = 0.5
        v_c = torch.zeros((1, 16, 1, 16), device=device, dtype=torch.float16)
        v_c[0, 0, 0, 0] = 49152.0
        v_c[0, 1, 0, 0] = -49152.0
        b_c = torch.ones((1, 16, 1), device=device, dtype=torch.float32)
        st_c = torch.zeros((1, 1, 16, 16), device=device, dtype=torch.float32)
        st_c[0, 0, 0, 0] = 49152.0
        st_c[0, 0, 1, 0] = -32768.0
        st_c_ref = st_c.clone()
        with torch.inference_mode():
            o_c = gated_delta_net(
                q_c, k_c, v_c, None, b_c, scale=1.0, use_qk_l2norm=False, state=st_c, commit=True
            )
            o_c_ref = gated_delta_net_reference(
                q_c,
                k_c,
                v_c,
                None,
                b_c,
                scale=1.0,
                use_qk_l2norm=False,
                state=st_c_ref,
                commit=True,
            )
        assert torch.isfinite(o_c).all()
        assert torch.isfinite(st_c).all()
        torch.testing.assert_close(o_c, o_c_ref, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(st_c, st_c_ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_net_opcheck_and_compile_fullgraph_dynamic(device: str) -> None:
    q, k, v, g, beta = _make_inputs(2, 5, 2, 4, 64, 64, device=device, dtype=torch.bfloat16)
    state = torch.zeros((2, 4, 64, 64), device=device, dtype=torch.float32)
    a_log = torch.randn((4,), device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn((4,), device=device, dtype=torch.float32) * 0.2
    nw = torch.randn((64,), device=device, dtype=torch.bfloat16)
    ng = torch.randn((2, 5, 4, 64), device=device, dtype=torch.bfloat16)
    torch.library.opcheck(
        torch.ops.piper_kernels.gated_delta_net.default,
        (
            q,
            k,
            v,
            g,
            beta,
            None,
            True,
            1e-6,
            state,
            None,
            None,
            None,
            None,
            None,
            None,
            True,
            None,
            None,
            None,
            None,
            None,
            None,
            "silu",
        ),
        test_utils=("test_schema", "test_faketensor"),
    )
    torch.library.opcheck(
        torch.ops.piper_kernels.gated_delta_net.default,
        (
            q,
            k,
            v,
            g,
            beta,
            None,
            True,
            1e-6,
            state,
            None,
            None,
            None,
            None,
            None,
            None,
            True,
            a_log,
            dt_bias,
            nw,
            1e-6,
            0.0,
            ng,
            "silu",
        ),
        test_utils=("test_schema", "test_faketensor"),
    )

    torch.compiler.reset()

    def run(
        qi: torch.Tensor,
        ki: torch.Tensor,
        vi: torch.Tensor,
        gi: torch.Tensor,
        bi: torch.Tensor,
        st: torch.Tensor,
    ) -> torch.Tensor:
        return gated_delta_net(qi, ki, vi, gi, bi, state=st, commit=True)

    backend = "inductor" if device == "cuda" else "aot_eager"
    counter = CompileCounterWithBackend(backend)
    compiled = torch.compile(run, backend=counter, fullgraph=True, dynamic=True)

    with torch.no_grad():
        # Keep batch/seq_len distinct from h_k=2 and h_v=4 to avoid Dynamo duck-sizing.
        for batch, seq_len in ((3, 5), (5, 19), (6, 65)):
            qi, ki, vi, gi, bi = _make_inputs(
                batch,
                seq_len,
                2,
                4,
                64,
                64,
                device=device,
                dtype=torch.bfloat16,
                seed=790 + seq_len,
            )
            assert gi is not None
            st_c = torch.zeros((batch, 4, 64, 64), device=device, dtype=torch.float32)
            st_r = st_c.clone()
            out_c = compiled(qi, ki, vi, gi, bi, st_c)
            out_r = gated_delta_net_reference(qi, ki, vi, gi, bi, state=st_r, commit=True)
            torch.testing.assert_close(out_c, out_r, rtol=3e-2, atol=3e-2)
            torch.testing.assert_close(st_c, st_r, rtol=3e-2, atol=3e-2)
    assert counter.frame_count == 1

    torch.compiler.reset()

    def run_fused(
        qi: torch.Tensor,
        ki: torch.Tensor,
        vi: torch.Tensor,
        ai: torch.Tensor,
        bi: torch.Tensor,
        al: torch.Tensor,
        dtb: torch.Tensor,
        nw_i: torch.Tensor,
        ng_i: torch.Tensor,
        st: torch.Tensor,
    ) -> torch.Tensor:
        return gated_delta_net(
            qi,
            ki,
            vi,
            ai,
            bi,
            a_log=al,
            dt_bias=dtb,
            norm_weight=nw_i,
            norm_eps=1e-6,
            norm_gate=ng_i,
            norm_gate_type="silu",
            state=st,
            commit=True,
        )

    fused_counter = CompileCounterWithBackend(backend)
    compiled_fused = torch.compile(run_fused, backend=fused_counter, fullgraph=True, dynamic=True)
    with torch.no_grad():
        for batch, seq_len in ((3, 5), (5, 19), (6, 65)):
            qi, ki, vi, _, _ = _make_inputs(
                batch,
                seq_len,
                2,
                4,
                64,
                64,
                device=device,
                dtype=torch.bfloat16,
                seed=820 + seq_len,
            )
            gen = torch.Generator(device="cpu").manual_seed(830 + seq_len)
            ai = torch.randn((batch, seq_len, 4), generator=gen).to(
                device=device, dtype=torch.bfloat16
            )
            bi = torch.randn((batch, seq_len, 4), generator=gen).to(
                device=device, dtype=torch.bfloat16
            )
            ng_i = torch.randn((batch, seq_len, 4, 64), generator=gen).to(
                device=device, dtype=torch.bfloat16
            )
            st_c = torch.zeros((batch, 4, 64, 64), device=device, dtype=torch.float32)
            st_r = st_c.clone()
            out_c = compiled_fused(qi, ki, vi, ai, bi, a_log, dt_bias, nw, ng_i, st_c)
            out_r = gated_delta_net_reference(
                qi,
                ki,
                vi,
                ai,
                bi,
                a_log=a_log,
                dt_bias=dt_bias,
                norm_weight=nw,
                norm_eps=1e-6,
                norm_gate=ng_i,
                norm_gate_type="silu",
                state=st_r,
                commit=True,
            )
            torch.testing.assert_close(out_c, out_r, rtol=5e-2, atol=1e-1)
            torch.testing.assert_close(st_c, st_r, rtol=3e-2, atol=3e-2)
    assert fused_counter.frame_count == 1


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("seq_len", [4, 70], ids=["recurrent", "chunked"])
def test_gated_delta_net_cudagraph_and_noncurrent_device(seq_len: int) -> None:
    q, k, v, g, beta = _make_inputs(2, seq_len, 2, 6, 128, 128, device="cuda", dtype=torch.bfloat16)
    assert g is not None
    state = torch.zeros((2, 6, 128, 128), device="cuda", dtype=torch.float32)
    state_init = torch.randn_like(state) * 0.1

    with torch.inference_mode():
        state.copy_(state_init)
        _ = gated_delta_net(q, k, v, g, beta, state=state, commit=True)
        torch.cuda.synchronize()

        state.copy_(state_init)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = gated_delta_net(q, k, v, g, beta, state=state, commit=True)

        q2, k2, v2, g2, b2 = _make_inputs(
            2, seq_len, 2, 6, 128, 128, device="cuda", dtype=torch.bfloat16, seed=811 + seq_len
        )
        assert g2 is not None
        q.copy_(q2)
        k.copy_(k2)
        v.copy_(v2)
        g.copy_(g2)
        beta.copy_(b2)
        state.copy_(state_init)
        graph.replay()
        torch.cuda.synchronize()

        ref_state = state_init.clone()
        ref_out = gated_delta_net_reference(q2, k2, v2, g2, b2, state=ref_state, commit=True)
        torch.testing.assert_close(cg_out, ref_out, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(state, ref_state, rtol=3e-2, atol=3e-2)

    if seq_len == 4 and torch.cuda.device_count() >= 2:
        with torch.cuda.device(0):
            dev1 = torch.device("cuda", 1)
            q1, k1, v1, g1, b1 = _make_inputs(
                2, 20, 2, 4, 64, 64, device="cuda:1", dtype=torch.bfloat16, seed=812
            )
            st1 = torch.zeros((2, 4, 64, 64), device=dev1, dtype=torch.float32)
            st1_ref = st1.clone()
            with torch.inference_mode():
                o1 = gated_delta_net(q1, k1, v1, g1, b1, state=st1, commit=True)
                o1_ref = gated_delta_net_reference(q1, k1, v1, g1, b1, state=st1_ref, commit=True)
            assert torch.cuda.current_device() == 0
            assert o1.device == dev1
            torch.testing.assert_close(o1, o1_ref, rtol=3e-2, atol=3e-2)
            torch.testing.assert_close(st1, st1_ref, rtol=3e-2, atol=3e-2)


def test_gated_delta_net_validation_meta_and_cpu_rejection() -> None:
    q, k, v, g, beta = _make_inputs(2, 4, 2, 4, 64, 64, device="cpu", dtype=torch.float32)
    state = torch.randn((2, 4, 64, 64), dtype=torch.float32)
    state_before = state.clone()
    version_before = state._version

    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        gated_delta_net([1.0], k, v, g, beta)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="divisible"):
        gated_delta_net(q, k, torch.randn(2, 4, 3, 64), None, torch.randn(2, 4, 3))
    with pytest.raises(ValueError, match="provided together"):
        gated_delta_net(q, k, v, g, beta, state=state, pending_key=k)
    with pytest.raises(ValueError, match="if and only if g"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            state=state,
            pending_key=k,
            pending_value=v,
            pending_g=None,
            pending_beta=beta,
            pending_len=torch.zeros(2, dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="requires state"):
        gated_delta_net(q, k, v, g, beta, state_indices=torch.zeros(2, dtype=torch.int32))
    overlap_state = torch.randn((2, 4, 64, 64), dtype=torch.float32)
    overlap_v = overlap_state.view(2, 64, 4, 64)[:, :4]
    with pytest.raises(ValueError, match="overlap"):
        gated_delta_net(q, k, overlap_v, g, beta, state=overlap_state)
    with pytest.raises(RuntimeError, match="autograd"):
        gated_delta_net(q.clone().requires_grad_(True), k, v, g, beta, state=state)
    with torch.inference_mode():
        inf_state = torch.zeros((2, 4, 64, 64), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="InferenceMode"):
        gated_delta_net(q, k, v, g, beta, state=inf_state)

    # CPU runtime execution is rejected before mutating state.
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        gated_delta_net(q, k, v, g, beta, state=state)
    assert torch.equal(state, state_before)
    assert state._version == version_before

    # Meta tensor shape/dtype inference.
    mq = torch.empty((2, 5, 2, 64), device="meta", dtype=torch.bfloat16)
    mk = torch.empty((2, 5, 2, 64), device="meta", dtype=torch.bfloat16)
    mv = torch.empty((2, 5, 6, 96), device="meta", dtype=torch.bfloat16)
    mb = torch.empty((2, 5, 6), device="meta", dtype=torch.float32)
    ms = torch.empty((2, 6, 64, 96), device="meta", dtype=torch.float32)
    mo = gated_delta_net(mq, mk, mv, None, mb, state=ms)
    assert mo.device.type == "meta"
    assert mo.shape == (2, 5, 6, 96)
    assert mo.dtype is torch.bfloat16


def test_gated_delta_net_fused_validation_and_meta() -> None:
    q, k, v, g, beta = _make_inputs(2, 4, 2, 4, 64, 64, device="cpu", dtype=torch.float32)
    overlap_state = torch.randn((2, 4, 64, 64), dtype=torch.float32)
    overlap_v = overlap_state.view(2, 64, 4, 64)[:, :4]
    a_log = torch.randn((4,), dtype=torch.float32)
    dt_bias = torch.randn((4,), dtype=torch.float32)
    nw_1d = torch.ones((64,), dtype=torch.float32)
    ng = torch.randn((2, 4, 4, 64), dtype=torch.float32)
    with pytest.raises(ValueError, match="dt_bias requires a_log"):
        gated_delta_net(q, k, v, g, beta, dt_bias=dt_bias)
    with pytest.raises(ValueError, match="a_log requires g"):
        gated_delta_net(q, k, v, None, beta, a_log=a_log)
    with pytest.raises(ValueError, match="a_log must have shape"):
        gated_delta_net(q, k, v, g, beta, a_log=torch.randn((8,), dtype=torch.float32))
    with pytest.raises(ValueError, match="dt_bias must have shape"):
        gated_delta_net(
            q, k, v, g, beta, a_log=a_log, dt_bias=torch.randn((8,), dtype=torch.float32)
        )
    with pytest.raises(ValueError, match="gate_type"):
        gated_delta_net(q, k, v, g, beta, norm_gate_type="gelu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight_offset requires weight"):
        gated_delta_net(q, k, v, g, beta, norm_weight_offset=1.0)
    with pytest.raises(ValueError, match="eps must be non-negative"):
        gated_delta_net(q, k, v, g, beta, norm_eps=-1e-6)
    with pytest.raises(ValueError, match="weight must have shape"):
        gated_delta_net(q, k, v, g, beta, norm_weight=torch.ones((32,), dtype=torch.float32))
    with pytest.raises(ValueError, match="weight must have shape"):
        gated_delta_net(q, k, v, g, beta, norm_weight=torch.ones((2, 64), dtype=torch.float32))
    with pytest.raises(ValueError, match="gate shape"):
        gated_delta_net(q, k, v, g, beta, norm_gate=torch.randn((2, 4, 4, 32), dtype=torch.float32))
    with pytest.raises(ValueError, match="overlap"):
        gated_delta_net(q, k, v, g, beta, norm_gate=overlap_v, state=overlap_state)
    with pytest.raises(RuntimeError, match="autograd"):
        gated_delta_net(q, k, v, g, beta, a_log=a_log.clone().requires_grad_(True))
    with pytest.raises(RuntimeError, match="autograd"):
        gated_delta_net(q, k, v, g, beta, norm_weight=nw_1d.clone().requires_grad_(True))
    with pytest.raises(RuntimeError, match="autograd"):
        gated_delta_net(q, k, v, g, beta, norm_gate=ng.clone().requires_grad_(True))
    mq = torch.empty((2, 5, 2, 64), device="meta", dtype=torch.bfloat16)
    mk = torch.empty((2, 5, 2, 64), device="meta", dtype=torch.bfloat16)
    mv = torch.empty((2, 5, 6, 96), device="meta", dtype=torch.bfloat16)
    mb = torch.empty((2, 5, 6), device="meta", dtype=torch.float32)
    ms = torch.empty((2, 6, 64, 96), device="meta", dtype=torch.float32)
    mo_fused = gated_delta_net(
        mq,
        mk,
        mv,
        torch.empty((2, 5, 6), device="meta", dtype=torch.bfloat16),
        mb,
        a_log=torch.empty((6,), device="meta", dtype=torch.float32),
        dt_bias=torch.empty((6,), device="meta", dtype=torch.float32),
        norm_weight=torch.empty((6, 96), device="meta", dtype=torch.bfloat16),
        norm_eps=1e-6,
        norm_weight_offset=1.0,
        norm_gate=torch.empty((2, 5, 6, 96), device="meta", dtype=torch.bfloat16),
        norm_gate_type="sigmoid",
        state=ms,
    )
    assert mo_fused.device.type == "meta"
    assert mo_fused.shape == (2, 5, 6, 96)
    assert mo_fused.dtype is torch.bfloat16


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("seq_len", [1, 4, 16, 65])
@pytest.mark.parametrize(
    ("h_k", "h_v", "d_k", "d_v", "norm_mode", "gate_type", "with_dt_bias"),
    [
        pytest.param(2, 4, 128, 128, "1d", "silu", True, id="qwen4-d128-1d-silu"),
        pytest.param(2, 4, 64, 64, "2d-offset", "sigmoid", False, id="d64-2d-offset-sigmoid"),
        pytest.param(2, 4, 64, 96, "weightless", "silu", True, id="nonpow2-d96-weightless"),
        pytest.param(2, 4, 64, 160, "1d-nogate", "silu", True, id="fallback-d160-1d-nogate"),
    ],
)
def test_gated_delta_net_fused_gates_and_norm_matches_reference(
    device: str,
    dtype: torch.dtype,
    seq_len: int,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
    norm_mode: str,
    gate_type: str,
    with_dt_bias: bool,
) -> None:
    batch = 2
    q, k, v, _, _ = _make_inputs(
        batch,
        seq_len,
        h_k,
        h_v,
        d_k,
        d_v,
        device=device,
        dtype=dtype,
        seed=910 + seq_len + d_v,
    )
    gen = torch.Generator(device="cpu").manual_seed(920 + seq_len + d_v)
    # Non-contiguous packed [B, T, 2*h_v] view for raw (a, b) and padded view for norm_gate.
    ab_packed = torch.randn((batch, seq_len, 2 * h_v), generator=gen).to(device=device, dtype=dtype)
    a = ab_packed[:, :, :h_v]
    b = ab_packed[:, :, h_v:]
    if seq_len >= 4:
        # Exercise extreme softplus tails (+35 / -35) without overflow or cancellation.
        a = a.clone()
        a[0, 0, 0] = 35.0
        a[0, 1, 0] = -35.0
    a_log = (torch.randn((h_v,), generator=gen) * 0.25).to(device=device, dtype=torch.float32)
    dt_bias = (
        (torch.randn((h_v,), generator=gen) * 0.25).to(device=device, dtype=torch.float32)
        if with_dt_bias
        else None
    )
    norm_weight: torch.Tensor | None
    norm_offset: float | None = None
    norm_gate: torch.Tensor | None = None
    if norm_mode == "1d":
        norm_weight = torch.randn((d_v,), generator=gen).to(device=device, dtype=dtype)
        z_pad = torch.randn((batch, seq_len, h_v, d_v + 8), generator=gen).to(
            device=device, dtype=dtype
        )
        norm_gate = z_pad[..., :d_v]
    elif norm_mode == "2d-offset":
        norm_weight = (torch.randn((h_v, d_v), generator=gen) * 0.1).to(device=device, dtype=dtype)
        norm_offset = 1.0
        norm_gate = torch.randn((batch, seq_len, h_v, d_v), generator=gen).to(
            device=device, dtype=dtype
        )
    elif norm_mode == "weightless":
        norm_weight = None
        norm_gate = torch.randn((batch, seq_len, h_v, d_v), generator=gen).to(
            device=device, dtype=dtype
        )
    else:
        norm_weight = torch.randn((d_v,), generator=gen).to(device=device, dtype=dtype)

    state_init = (torch.randn((batch, h_v, d_k, d_v), generator=gen) * 0.2).to(
        device=device, dtype=torch.float32
    )
    state_actual = state_init.clone()
    state_ref = state_init.clone()
    gt = "silu" if gate_type == "silu" else "sigmoid"

    with torch.inference_mode():
        actual = gated_delta_net(
            q,
            k,
            v,
            a,
            b,
            a_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            norm_eps=1e-5,
            norm_weight_offset=norm_offset,
            norm_gate=norm_gate,
            norm_gate_type=gt,
            state=state_actual,
            commit=True,
        )
        expected = gated_delta_net_reference(
            q,
            k,
            v,
            a,
            b,
            a_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            norm_eps=1e-5,
            norm_weight_offset=norm_offset,
            norm_gate=norm_gate,
            norm_gate_type=gt,
            state=state_ref,
            commit=True,
        )
    rtol, atol = _gdn_tol(dtype)
    # Chunked BF16 RMSNorm divides by per-head RMS (~0.15), amplifying ~0.005 WY rounding ~6x.
    out_rtol, out_atol = (
        (5e-2, 8e-2) if (dtype is torch.bfloat16 and seq_len >= 16) else (rtol, atol)
    )
    assert actual.dtype is dtype
    torch.testing.assert_close(actual, expected, rtol=out_rtol, atol=out_atol)
    torch.testing.assert_close(state_actual, state_ref, rtol=rtol, atol=atol)


@pytest.mark.gpu
@_gpu
@pytest.mark.parametrize("seq_len", [1, 4, 20], ids=["decode", "mtp", "chunked"])
def test_gated_delta_net_fused_pending_replay_and_cudagraph(seq_len: int) -> None:
    batch, h_k, h_v, d_k, d_v = 2, 2, 4, 128, 128
    q, k, v, _, _ = _make_inputs(
        batch, seq_len, h_k, h_v, d_k, d_v, device="cuda", dtype=torch.bfloat16, seed=940 + seq_len
    )
    pk, _, pv, _, _ = _make_inputs(
        batch, 3, h_k, h_v, d_k, d_v, device="cuda", dtype=torch.bfloat16, seed=950 + seq_len
    )
    gen = torch.Generator(device="cpu").manual_seed(960 + seq_len)
    a = torch.randn((batch, seq_len, h_v), generator=gen).to(device="cuda", dtype=torch.bfloat16)
    b = torch.randn((batch, seq_len, h_v), generator=gen).to(device="cuda", dtype=torch.bfloat16)
    pa = torch.randn((batch, 3, h_v), generator=gen).to(device="cuda", dtype=torch.bfloat16)
    pb = torch.randn((batch, 3, h_v), generator=gen).to(device="cuda", dtype=torch.bfloat16)
    a_log = (torch.randn((h_v,), generator=gen) * 0.2).to(device="cuda", dtype=torch.float32)
    dt_bias = (torch.randn((h_v,), generator=gen) * 0.2).to(device="cuda", dtype=torch.float32)
    nw = torch.randn((d_v,), generator=gen).to(device="cuda", dtype=torch.bfloat16)
    ng = torch.randn((batch, seq_len, h_v, d_v), generator=gen).to(
        device="cuda", dtype=torch.bfloat16
    )
    plen = torch.tensor([2, 1], device="cuda", dtype=torch.int32)
    slots = torch.tensor([2, -1], device="cuda", dtype=torch.int32)
    state_init = (torch.randn((4, h_v, d_k, d_v), generator=gen) * 0.1).to(
        device="cuda", dtype=torch.float32
    )
    state_actual = state_init.clone()
    state_ref = state_init.clone()

    with torch.inference_mode():
        actual = gated_delta_net(
            q,
            k,
            v,
            a,
            b,
            a_log=a_log,
            dt_bias=dt_bias,
            norm_weight=nw,
            norm_gate=ng,
            state=state_actual,
            state_indices=slots,
            pending_key=pk,
            pending_value=pv,
            pending_g=pa,
            pending_beta=pb,
            pending_len=plen,
            commit=True,
        )
        expected = gated_delta_net_reference(
            q,
            k,
            v,
            a,
            b,
            a_log=a_log,
            dt_bias=dt_bias,
            norm_weight=nw,
            norm_gate=ng,
            state=state_ref,
            state_indices=slots,
            pending_key=pk,
            pending_value=pv,
            pending_g=pa,
            pending_beta=pb,
            pending_len=plen,
            commit=True,
        )
        torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(state_actual, state_ref, rtol=3e-2, atol=3e-2)
        # Guard slots 0, 1, 3 must remain completely untouched.
        torch.testing.assert_close(state_actual[[0, 1, 3]], state_init[[0, 1, 3]])

        # Verify CUDA/HIP Graph capture and replay with fused args.
        state_cg = state_init.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = gated_delta_net(
                q,
                k,
                v,
                a,
                b,
                a_log=a_log,
                dt_bias=dt_bias,
                norm_weight=nw,
                norm_gate=ng,
                state=state_cg,
                state_indices=slots,
                pending_key=pk,
                pending_value=pv,
                pending_g=pa,
                pending_beta=pb,
                pending_len=plen,
                commit=True,
            )
        state_cg.copy_(state_init)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(cg_out, expected, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(state_cg, state_ref, rtol=3e-2, atol=3e-2)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(("d_k", "d_v"), [(64, 160), (128, 128)], ids=["splitv-d160", "d128"])
def test_gated_delta_net_split_v_norm_preserves_fp32_before_cast(
    device: str,
    d_k: int,
    d_v: int,
) -> None:
    """Split-V post-pass RMSNorm must normalize FP32 outputs before casting to query.dtype."""
    torch.manual_seed(911)
    batch, h_k, h_v = 2, 2, 4
    a_log = torch.full((h_v,), -2.0, device=device, dtype=torch.float16)
    dt_bias = torch.zeros(h_v, device=device, dtype=torch.float16)
    nw = torch.randn(h_v, d_v, device=device, dtype=torch.float16) * 0.25

    with torch.inference_mode():
        # Recurrent decode & MTP with a finite FP32 state producing raw outputs ~2e5 (> FP16 max).
        for seq_len in (1, 4):
            q, k, v, a, b = _make_inputs(
                batch, seq_len, h_k, h_v, d_k, d_v, device=device, dtype=torch.float16, seed=912
            )
            assert a is not None
            state_init = torch.randn(batch, h_v, d_k, d_v, device=device, dtype=torch.float32) * 2e5
            # Test both contiguous gate (rms_norm_triton path) and non-unit last stride (reference).
            ng_contig = torch.randn(batch, seq_len, h_v, d_v, device=device, dtype=torch.float16)
            ng_strided = torch.randn(
                batch, seq_len, h_v, d_v * 2, device=device, dtype=torch.float16
            )[..., ::2]
            for ng in (ng_contig, ng_strided):
                state_actual = state_init.clone()
                state_ref = state_init.clone()
                actual = gated_delta_net(
                    q,
                    k,
                    v,
                    a,
                    b,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    norm_weight=nw,
                    norm_eps=1e-5,
                    norm_weight_offset=1.0,
                    norm_gate=ng,
                    norm_gate_type="silu",
                    state=state_actual,
                    commit=True,
                )
                expected = gated_delta_net_reference(
                    q,
                    k,
                    v,
                    a,
                    b,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    norm_weight=nw,
                    norm_eps=1e-5,
                    norm_weight_offset=1.0,
                    norm_gate=ng,
                    norm_gate_type="silu",
                    state=state_ref,
                    commit=True,
                )
                assert actual.dtype is torch.float16
                assert torch.isfinite(actual).all()
                torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(state_actual, state_ref, rtol=1e-3, atol=1e-1)

        # Chunked prefill: intermediate FP16 chunk state stays O(1) while large query scale pushes
        # raw FP32 chunk outputs well past FP16 max (65504) before output RMSNorm.
        q_c, k_c, v_c, a_c, b_c = _make_inputs(
            batch, 16, h_k, h_v, d_k, d_v, device=device, dtype=torch.float16, seed=915
        )
        assert a_c is not None
        v_c = v_c + 1.0
        ng_c = torch.randn(batch, 16, h_v, d_v, device=device, dtype=torch.float16)
        actual_c = gated_delta_net(
            q_c,
            k_c,
            v_c,
            a_c,
            b_c,
            a_log=a_log,
            dt_bias=dt_bias,
            scale=2e5,
            norm_weight=nw,
            norm_eps=1e-5,
            norm_weight_offset=1.0,
            norm_gate=ng_c,
            norm_gate_type="sigmoid",
        )
        expected_c = gated_delta_net_reference(
            q_c,
            k_c,
            v_c,
            a_c,
            b_c,
            a_log=a_log,
            dt_bias=dt_bias,
            scale=2e5,
            norm_weight=nw,
            norm_eps=1e-5,
            norm_weight_offset=1.0,
            norm_gate=ng_c,
            norm_gate_type="sigmoid",
        )
        assert actual_c.dtype is torch.float16
        assert torch.isfinite(actual_c).all()
        torch.testing.assert_close(actual_c, expected_c, rtol=2e-2, atol=2e-2)


def test_softplus_decay_gates_validation_meta_and_cpu_rejection() -> None:
    with pytest.raises(TypeError, match=r"torch\.Tensor"):
        softplus_decay_gates([1.0], torch.randn(4), torch.randn(4))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="match a shape"):
        softplus_decay_gates(torch.randn(2, 4), torch.randn(2, 8), torch.randn(4))
    with pytest.raises(ValueError, match="a_log"):
        softplus_decay_gates(torch.randn(2, 4), torch.randn(2, 4), torch.randn(8))
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        softplus_decay_gates(torch.randn(2, 4), torch.randn(2, 4), torch.zeros(4))
    for meta_shape in ((2, 4, 48), (0, 48)):
        ma = torch.empty(meta_shape, device="meta", dtype=torch.float32, requires_grad=True)
        mb_g = torch.empty(meta_shape, device="meta", dtype=torch.float32, requires_grad=True)
        mal = torch.empty((48,), device="meta", dtype=torch.float32, requires_grad=True)
        mg, mbeta = softplus_decay_gates(ma, mb_g, mal)
        assert mg.device.type == "meta"
        assert mg.requires_grad
        assert mbeta.requires_grad


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("with_bias", [False, True])
def test_softplus_decay_gates_parity_strided_and_overflow_safe(
    device: str,
    dtype: torch.dtype,
    with_bias: bool,
) -> None:
    torch.manual_seed(830)
    # Include extreme positive/negative values to verify overflow-safe softplus threshold=20.
    a = torch.randn(2, 7, 48, device=device, dtype=dtype) * 40.0
    b = torch.randn(2, 7, 48, device=device, dtype=dtype) * 5.0
    a_log = (torch.randn(48, device=device, dtype=torch.float32) * 0.5).to(dtype)
    dt_bias = torch.randn(48, device=device, dtype=dtype) if with_bias else None

    # Also test split packed [..., 2*H] and interleaved [..., H, 2] strided views + _neg_view.
    packed_split = torch.randn(2, 5, 96, device=device, dtype=dtype)
    packed_interleaved = torch.randn(2, 5, 48, 2, device=device, dtype=dtype)
    a_5d = torch.randn(2, 2, 3, 2, 48, device=device, dtype=dtype).transpose(1, 3)
    b_5d = torch.randn(2, 2, 3, 2, 48, device=device, dtype=dtype).transpose(1, 3)

    with torch.inference_mode():
        for ai, bi in (
            (a, b),
            (packed_split[..., :48], packed_split[..., 48:]),
            (packed_interleaved[..., 0], packed_interleaved[..., 1]),
            (a_5d, b_5d),
            (torch._neg_view(a), torch._neg_view(b)),
        ):
            g_act, beta_act = softplus_decay_gates(ai, bi, a_log, dt_bias)
            g_ref, beta_ref = softplus_decay_gates_reference(ai, bi, a_log, dt_bias)
            assert g_act.dtype is torch.float32
            assert beta_act.dtype is torch.float32
            assert torch.isfinite(g_act).all()
            assert torch.isfinite(beta_act).all()
            torch.testing.assert_close(g_act, g_ref, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(beta_act, beta_ref, rtol=1e-5, atol=1e-5)

        # Negative-tail cancellation guard across the full FP32 negative range.
        if dtype is torch.float32 and not with_bias:
            a_neg = torch.tensor([[-30.0, -20.0, -15.0, -10.0, -5.0, 0.0, 25.0]], device=device)
            b_neg = torch.zeros_like(a_neg)
            a_log_pos = torch.tensor([30.0, 20.0, 15.0, 10.0, 5.0, 0.0, 0.0], device=device)
            g_tail, _ = softplus_decay_gates(a_neg, b_neg, a_log_pos)
            g_tail_ref, _ = softplus_decay_gates_reference(a_neg, b_neg, a_log_pos)
            torch.testing.assert_close(g_tail, g_tail_ref, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_softplus_decay_gates_compile_and_autograd_connectivity(device: str) -> None:
    torch.compiler.reset()
    a_log = torch.randn(48, device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(48, device=device, dtype=torch.float32) * 0.1

    def run(ai: torch.Tensor, bi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return softplus_decay_gates(ai, bi, a_log, dt_bias)

    backend = "inductor" if device == "cuda" else "aot_eager"
    counter = CompileCounterWithBackend(backend)
    compiled = torch.compile(run, backend=counter, fullgraph=True, dynamic=True)

    with torch.no_grad():
        for shape in ((2, 5, 48), (3, 17, 48)):
            ai = torch.randn(shape, device=device, dtype=torch.bfloat16)
            bi = torch.randn(shape, device=device, dtype=torch.bfloat16)
            ga, ba = compiled(ai, bi)
            gr, br = softplus_decay_gates_reference(ai, bi, a_log, dt_bias)
            torch.testing.assert_close(ga, gr, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(ba, br, rtol=1e-5, atol=1e-5)
    assert counter.frame_count == 1

    # Compiled _neg_view preserves negation.
    torch.compiler.reset()
    compiled_neg = torch.compile(
        lambda ai, bi: softplus_decay_gates(
            torch._neg_view(ai), torch._neg_view(bi), a_log, dt_bias
        ),
        backend=backend,
        fullgraph=True,
    )
    with torch.no_grad():
        an = torch.randn(2, 4, 48, device=device, dtype=torch.bfloat16)
        bn = torch.randn(2, 4, 48, device=device, dtype=torch.bfloat16)
        gn, bn_out = compiled_neg(an, bn)
        gn_r, bn_r = softplus_decay_gates_reference(-an, -bn, a_log, dt_bias)
        torch.testing.assert_close(gn, gn_r, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(bn_out, bn_r, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_softplus_decay_gates_autograd_empty_and_meta(device: str) -> None:
    a_g = torch.randn(2, 4, 48, device=device, dtype=torch.float32, requires_grad=True)
    b_g = torch.randn(2, 4, 48, device=device, dtype=torch.float32, requires_grad=True)
    al_g = torch.randn(48, device=device, dtype=torch.float32, requires_grad=True)
    dt_g = torch.randn(48, device=device, dtype=torch.float32, requires_grad=True)
    gg, bg = softplus_decay_gates(a_g, b_g, al_g, dt_g)
    (gg.sum() + bg.sum()).backward()
    assert a_g.grad is not None
    assert b_g.grad is not None
    assert al_g.grad is not None
    assert dt_g.grad is not None

    a_empty = torch.empty((0, 48), device=device, dtype=torch.bfloat16, requires_grad=True)
    b_empty = torch.empty((0, 48), device=device, dtype=torch.bfloat16, requires_grad=True)
    al_e = torch.randn(48, device=device, dtype=torch.float32, requires_grad=True)
    dt_e = torch.randn(48, device=device, dtype=torch.float32, requires_grad=True)
    ge, be = softplus_decay_gates(a_empty, b_empty, al_e, dt_e)
    assert ge.requires_grad
    assert be.requires_grad
    (ge.sum() + be.sum()).backward()
    assert a_empty.grad is not None
    assert b_empty.grad is not None
    assert al_e.grad is not None
    torch.testing.assert_close(al_e.grad, torch.zeros_like(al_e))
    assert dt_e.grad is not None
    torch.testing.assert_close(dt_e.grad, torch.zeros_like(dt_e))

    for meta_shape in ((2, 4, 48), (0, 48)):
        ma = torch.empty(meta_shape, device="meta", dtype=torch.float32, requires_grad=True)
        mb = torch.empty(meta_shape, device="meta", dtype=torch.float32, requires_grad=True)
        mal = torch.empty((48,), device="meta", dtype=torch.float32, requires_grad=True)
        mg, mbeta = softplus_decay_gates(ma, mb, mal)
        assert mg.device.type == "meta"
        assert mg.requires_grad
        assert mbeta.requires_grad

    if device == "cpu":
        with pytest.raises(TypeError, match=r"torch\.Tensor"):
            softplus_decay_gates([1.0], torch.randn(4), torch.randn(4))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="match a shape"):
            softplus_decay_gates(torch.randn(2, 4), torch.randn(2, 8), torch.randn(4))
        with pytest.raises(ValueError, match="a_log"):
            softplus_decay_gates(torch.randn(2, 4), torch.randn(2, 4), torch.randn(8))


def _assert_zero_spills(
    source: ASTSource,
    *,
    target: GPUTarget,
    num_warps: int,
    num_stages: int | None = None,
    lds_only_fences: bool = False,
) -> None:
    options: dict[str, object] = {"num_warps": num_warps}
    if num_stages is not None:
        options["num_stages"] = num_stages
    options.update(triton_gdn.lds_only_fence_options(lds_only_fences))
    if target.backend == "hip":
        compiled = triton.compile(source, target=target, options=options)
        assert compiled.asm["hsaco"]
        amdgcn = compiled.asm["amdgcn"]
        vgpr_spills = re.search(r"\.vgpr_spill_count:\s*(\d+)", amdgcn)
        priv_size = re.search(r"\.private_segment_fixed_size:\s*(\d+)", amdgcn)
        assert vgpr_spills is not None
        assert int(vgpr_spills.group(1)) == 0
        assert priv_size is not None
        assert int(priv_size.group(1)) == 0
        if lds_only_fences and torch.version.hip is not None:
            assert re.search(r"\bglobal_inv\b", amdgcn) is None
        return
    compiled, spills = compile_with_spill_stores(source, target=target, options=options)
    assert compiled.asm["ptx"]
    assert spills == 0


def _gdn_zero_spill_specs(
    target: GPUTarget,
) -> list[tuple[ASTSource, int, int | None, bool]]:
    accel = AcceleratorTarget.from_compiler_target(target)
    sched_bf16 = triton_gdn._select_chunk_schedule(
        accel, dtype=torch.bfloat16, block_k=128, d_v=128
    )
    sched_fp16 = triton_gdn._select_chunk_schedule(accel, dtype=torch.float16, block_k=128, d_v=128)

    rec_sig = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "v_ptr": "*bf16",
        "g_ptr": "*fp32",
        "beta_ptr": "*fp32",
        "a_log_ptr": "*fp32",
        "dt_bias_ptr": "*fp32",
        "nw_ptr": "*bf16",
        "z_ptr": "*bf16",
        "state_ptr": "*fp32",
        "state_idx_ptr": "*i32",
        "pk_ptr": "*bf16",
        "pv_ptr": "*bf16",
        "pg_ptr": "*fp32",
        "pb_ptr": "*fp32",
        "plen_ptr": "*i32",
        "o_ptr": "*bf16",
        **dict.fromkeys(
            ("seq_len", "h_v", "d_k", "d_v", "gqa_ratio", "num_slots", "pend_cap"), "i32"
        ),
        "scale": "fp32",
        "l2norm_eps": "fp32",
        "norm_eps": "fp32",
        "norm_weight_offset": "fp32",
        **dict.fromkeys(
            (
                "stride_qb",
                "stride_qt",
                "stride_qh",
                "stride_qd",
                "stride_kb",
                "stride_kt",
                "stride_kh",
                "stride_kd",
                "stride_vb",
                "stride_vt",
                "stride_vh",
                "stride_vd",
                "stride_gb",
                "stride_gt",
                "stride_gh",
                "stride_bb",
                "stride_bt",
                "stride_bh",
                "stride_alog",
                "stride_dt",
                "stride_nwh",
                "stride_nw",
                "stride_zb",
                "stride_zt",
                "stride_zh",
                "stride_zd",
                "stride_sb",
                "stride_sh",
                "stride_sk",
                "stride_sv",
                "stride_si",
                "stride_pkb",
                "stride_pkt",
                "stride_pkh",
                "stride_pkd",
                "stride_pvb",
                "stride_pvt",
                "stride_pvh",
                "stride_pvd",
                "stride_pgb",
                "stride_pgt",
                "stride_pgh",
                "stride_pbb",
                "stride_pbt",
                "stride_pbh",
                "stride_pl",
                "stride_ob",
                "stride_ot",
                "stride_oh",
                "stride_od",
            ),
            "i64",
        ),
    }
    prep_sig = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "q_out_ptr": "*bf16",
        "k_out_ptr": "*bf16",
        **dict.fromkeys(("seq_len", "h_k", "d_k"), "i32"),
        "l2norm_eps": "fp32",
        **dict.fromkeys(
            (
                "stride_qb",
                "stride_qt",
                "stride_qh",
                "stride_qd",
                "stride_kb",
                "stride_kt",
                "stride_kh",
                "stride_kd",
                "stride_ob",
                "stride_ot",
                "stride_oh",
            ),
            "i64",
        ),
    }
    kkt_sig = {
        "k_ptr": "*bf16",
        "g_ptr": "*fp32",
        "beta_ptr": "*fp32",
        "a_log_ptr": "*fp32",
        "dt_bias_ptr": "*fp32",
        "g_cum_ptr": "*fp32",
        "a_ptr": "*fp32",
        **dict.fromkeys(("seq_len", "h_v", "d_k", "gqa_ratio"), "i32"),
        **dict.fromkeys(
            (
                "stride_kb",
                "stride_kt",
                "stride_kh",
                "stride_gb",
                "stride_gt",
                "stride_gh",
                "stride_bb",
                "stride_bt",
                "stride_bh",
                "stride_alog",
                "stride_dt",
                "stride_gcb",
                "stride_gct",
                "stride_gch",
                "stride_abh",
                "stride_ac",
                "stride_ar",
            ),
            "i64",
        ),
    }
    wy_sig = {
        "t_ptr": "*bf16",
        "k_ptr": "*bf16",
        "v_ptr": "*bf16",
        "g_cum_ptr": "*fp32",
        "beta_ptr": "*fp32",
        "w_ptr": "*bf16",
        "u_ptr": "*fp32",
        **dict.fromkeys(("seq_len", "h_v", "d_k", "d_v", "gqa_ratio"), "i32"),
        **dict.fromkeys(
            (
                "stride_tbh",
                "stride_tc",
                "stride_tr",
                "stride_kb",
                "stride_kt",
                "stride_kh",
                "stride_vb",
                "stride_vt",
                "stride_vh",
                "stride_vd",
                "stride_gcb",
                "stride_gct",
                "stride_gch",
                "stride_bb",
                "stride_bt",
                "stride_bh",
                "stride_wb",
                "stride_wt",
                "stride_wh",
                "stride_ub",
                "stride_ut",
                "stride_uh",
            ),
            "i64",
        ),
    }
    scan_sig = {
        "k_ptr": "*bf16",
        "w_ptr": "*bf16",
        "u_ptr": "*fp32",
        "g_cum_ptr": "*fp32",
        "state_ptr": "*fp32",
        "state_idx_ptr": "*i32",
        "h_ptr": "*bf16",
        "v_new_ptr": "*bf16",
        **dict.fromkeys(
            ("seq_len", "num_chunks", "h_v", "d_k", "d_v", "gqa_ratio", "num_slots"), "i32"
        ),
        **dict.fromkeys(
            (
                "stride_kb",
                "stride_kt",
                "stride_kh",
                "stride_wb",
                "stride_wt",
                "stride_wh",
                "stride_ub",
                "stride_ut",
                "stride_uh",
                "stride_gcb",
                "stride_gct",
                "stride_gch",
                "stride_sb",
                "stride_sh",
                "stride_sk",
                "stride_sv",
                "stride_si",
                "stride_hbh",
                "stride_hc",
                "stride_hk",
                "stride_vnb",
                "stride_vnt",
                "stride_vnh",
            ),
            "i64",
        ),
    }
    out_sig = {
        "q_ptr": "*bf16",
        "k_ptr": "*bf16",
        "h_ptr": "*bf16",
        "v_new_ptr": "*bf16",
        "g_cum_ptr": "*fp32",
        "nw_ptr": "*bf16",
        "z_ptr": "*bf16",
        "o_ptr": "*bf16",
        **dict.fromkeys(("seq_len", "h_v", "d_k", "d_v", "gqa_ratio"), "i32"),
        "scale": "fp32",
        "norm_eps": "fp32",
        "norm_weight_offset": "fp32",
        **dict.fromkeys(
            (
                "stride_qb",
                "stride_qt",
                "stride_qh",
                "stride_kb",
                "stride_kt",
                "stride_kh",
                "stride_hbh",
                "stride_hc",
                "stride_hk",
                "stride_vnb",
                "stride_vnt",
                "stride_vnh",
                "stride_gcb",
                "stride_gct",
                "stride_gch",
                "stride_nwh",
                "stride_nw",
                "stride_zb",
                "stride_zt",
                "stride_zh",
                "stride_zd",
                "stride_ob",
                "stride_ot",
                "stride_oh",
            ),
            "i64",
        ),
    }
    out_fp16_sig = {
        **out_sig,
        "q_ptr": "*fp16",
        "k_ptr": "*fp16",
        "h_ptr": "*fp16",
        "v_new_ptr": "*fp16",
        "nw_ptr": "*fp16",
        "z_ptr": "*fp16",
        "o_ptr": "*fp16",
    }
    tril_sig = {
        "a_ptr": "*fp32",
        "t_ptr": "*bf16",
        **dict.fromkeys(
            ("stride_abh", "stride_ac", "stride_ar", "stride_tbh", "stride_tc", "stride_tr"),
            "i64",
        ),
    }
    gate_sig = {
        "a_ptr": "*bf16",
        "b_ptr": "*bf16",
        "a_log_ptr": "*bf16",
        "dt_bias_ptr": "*bf16",
        "g_ptr": "*fp32",
        "beta_ptr": "*fp32",
        "num_heads": "i32",
        **dict.fromkeys(
            (
                "n1",
                "n2",
                "sa0",
                "sa1",
                "sa2",
                "sa_last",
                "sb0",
                "sb1",
                "sb2",
                "sb_last",
                "sa_log",
                "sdt_bias",
                "sout_row",
            ),
            "i64",
        ),
    }

    def _rec_spec(
        block_k: int, *, d_v: int = 0, fused: bool = False
    ) -> tuple[ASTSource, int, int | None, bool]:
        rec = triton_gdn._select_recurrent_schedule(accel, block_k, d_v=d_v, has_rms_norm=fused)
        fuse_norm = fused and d_v > 0 and rec.block_v >= d_v
        sig = {**rec_sig, "o_ptr": "*fp32"} if (fused and not fuse_norm) else rec_sig
        return (
            ASTSource(
                triton_gdn.gdn_recurrent_kernel,
                sig,
                constexprs={
                    "has_g": True,
                    "fuse_softplus": fused,
                    "has_dt_bias": fused,
                    "use_qk_l2norm": True,
                    "fuse_norm": fuse_norm,
                    "has_norm_weight": fuse_norm,
                    "has_norm_gate": fuse_norm,
                    "norm_gate_silu": True,
                    "has_state": True,
                    "has_state_indices": True,
                    "has_pending": True,
                    "commit_x": True,
                    "block_k": block_k,
                    "block_v": rec.block_v,
                },
            ),
            rec.num_warps,
            None,
            rec.lds_only_fences,
        )

    def _scan_spec(
        sched: triton_gdn.GdnChunkSchedule, slice_k: int
    ) -> tuple[ASTSource, int, int | None, bool]:
        return (
            ASTSource(
                triton_gdn.gdn_chunk_state_scan_kernel,
                scan_sig,
                constexprs={
                    "has_g": True,
                    "has_state": True,
                    "has_state_indices": True,
                    "commit_x": True,
                    "is_fp32": False,
                    "has_k2": False,
                    "chunk_size": 64,
                    "slice_k": slice_k,
                    "block_v": sched.scan_block_v,
                },
            ),
            sched.scan_warps,
            sched.scan_stages,
            sched.lds_only_fences,
        )

    def _out_spec(
        sig: dict[str, str], sched: triton_gdn.GdnChunkSchedule, *, fused_norm: bool = False
    ) -> tuple[ASTSource, int, int | None, bool]:
        return (
            ASTSource(
                triton_gdn.gdn_chunk_output_kernel,
                sig,
                constexprs={
                    "has_g": True,
                    "fuse_norm": fused_norm,
                    "has_norm_weight": fused_norm,
                    "has_norm_gate": fused_norm,
                    "norm_gate_silu": True,
                    "is_fp32": False,
                    "pre_decay_q": sched.out_pre_decay_q,
                    "chunk_size": 64,
                    "block_k": sched.out_block_k,
                    "block_v": sched.out_block_v,
                },
            ),
            sched.out_warps,
            sched.out_stages,
            sched.lds_only_fences,
        )

    specs: list[tuple[ASTSource, int, int | None, bool]] = [
        _rec_spec(128),
        _rec_spec(128, d_v=128, fused=True),
        _rec_spec(128, d_v=160, fused=True),
        _rec_spec(64, d_v=64, fused=True),
        (
            ASTSource(
                triton_gdn.gdn_prepare_qk_kernel,
                prep_sig,
                constexprs={
                    "use_qk_l2norm": True,
                    "block_t": sched_bf16.prep_block_t,
                    "block_k": 128,
                },
            ),
            4,
            None,
            False,
        ),
        (
            ASTSource(
                triton_gdn.gdn_chunk_kkt_cumsum_kernel,
                kkt_sig,
                constexprs={
                    "has_g": True,
                    "fuse_softplus": True,
                    "has_dt_bias": True,
                    "is_fp32": False,
                    "chunk_size": 64,
                    "block_k": 128,
                },
            ),
            4,
            None,
            sched_bf16.lds_only_fences,
        ),
        (
            ASTSource(
                triton_gdn.gdn_chunk_solve_tril_kernel,
                tril_sig,
                constexprs={},
            ),
            sched_bf16.tril_warps,
            None,
            sched_bf16.lds_only_fences,
        ),
        (
            ASTSource(
                triton_gdn.gdn_chunk_wy_kernel,
                wy_sig,
                constexprs={
                    "has_g": True,
                    "fuse_softplus": True,
                    "is_fp32": False,
                    "chunk_size": 64,
                    "block_d": sched_bf16.wy_block_d,
                },
            ),
            sched_bf16.wy_warps,
            1,
            sched_bf16.lds_only_fences,
        ),
        _scan_spec(sched_bf16, 128),
        _out_spec(out_sig, sched_bf16, fused_norm=True),
        _out_spec(
            out_fp16_sig if sched_fp16.out_block_v >= 128 else {**out_fp16_sig, "o_ptr": "*fp32"},
            sched_fp16,
            fused_norm=(sched_fp16.out_block_v >= 128),
        ),
        _out_spec({**out_fp16_sig, "o_ptr": "*fp32"}, sched_fp16, fused_norm=False),
        (
            ASTSource(
                triton_gdn.softplus_decay_gates_kernel,
                gate_sig,
                constexprs={"is_2d_strided": False, "has_dt_bias": True, "block_h": 64},
            ),
            1,
            None,
            False,
        ),
    ]
    if target.backend == "hip":
        sched_d64 = triton_gdn._select_chunk_schedule(
            accel, dtype=torch.bfloat16, block_k=64, d_v=64
        )
        specs.extend(
            [
                _rec_spec(64),
                _rec_spec(256),
                _scan_spec(sched_d64, 64),
                _out_spec(out_sig, sched_d64, fused_norm=True),
            ]
        )
    return specs


@pytest.mark.parametrize("arch", ["gfx1200", "gfx1201"])
def test_gdn_rdna4_policy_schedules(arch: str) -> None:
    target = AcceleratorTarget("hip", arch)

    rec_64 = triton_gdn._select_recurrent_schedule(target, 64)
    rec_128 = triton_gdn._select_recurrent_schedule(target, 128)
    rec_256 = triton_gdn._select_recurrent_schedule(target, 256)
    assert (rec_64.block_v, rec_64.num_warps, rec_64.lds_only_fences) == (32, 2, True)
    assert (rec_128.block_v, rec_128.num_warps, rec_128.lds_only_fences) == (64, 8, True)
    assert (rec_256.block_v, rec_256.num_warps, rec_256.lds_only_fences) == (32, 8, True)

    rec_128_norm = triton_gdn._select_recurrent_schedule(target, 128, d_v=128, has_rms_norm=True)
    assert (rec_128_norm.block_v, rec_128_norm.num_warps, rec_128_norm.lds_only_fences) == (
        128,
        16,
        True,
    )
    rec_64_norm = triton_gdn._select_recurrent_schedule(target, 64, d_v=64, has_rms_norm=True)
    assert (rec_64_norm.block_v, rec_64_norm.num_warps, rec_64_norm.lds_only_fences) == (
        64,
        4,
        True,
    )

    # NVIDIA SM80+ fuses d_k/d_v <= 64 in-register (0 spills) and keeps split-V at d=128
    # to saturate 82-170 SMs without spilling.
    sm120 = AcceleratorTarget.from_compiler_target(GPUTarget("cuda", 120, 32))
    nv_64 = triton_gdn._select_recurrent_schedule(sm120, 64, d_v=64, has_rms_norm=True)
    assert (nv_64.block_v, nv_64.num_warps) == (64, 8)
    nv_128 = triton_gdn._select_recurrent_schedule(sm120, 128, d_v=128, has_rms_norm=True)
    assert (nv_128.block_v, nv_128.num_warps) == (16, 2)

    for dtype in (torch.bfloat16, torch.float16):
        s128 = triton_gdn._select_chunk_schedule(target, dtype=dtype, block_k=128, d_v=128)
        assert s128.lds_only_fences is True
        assert s128.tril_warps == 2
        assert (s128.wy_block_d, s128.wy_warps) == (128, 8)
        assert (s128.scan_block_v, s128.scan_warps, s128.scan_stages) == (64, 8, 1)
        assert (s128.out_pre_decay_q, s128.out_block_k, s128.out_block_v, s128.out_warps) == (
            False,
            64,
            128,
            8,
        )

        s64 = triton_gdn._select_chunk_schedule(target, dtype=dtype, block_k=64, d_v=64)
        assert (s64.wy_block_d, s64.wy_warps) == (64, 8)
        assert (s64.scan_block_v, s64.scan_warps) == (16, 4)
        assert (s64.out_pre_decay_q, s64.out_block_v, s64.out_warps) == (False, 64, 4)

    s_fp32 = triton_gdn._select_chunk_schedule(target, dtype=torch.float32, block_k=128, d_v=128)
    assert s_fp32.lds_only_fences is True
    assert (s_fp32.tril_warps, s_fp32.out_block_k, s_fp32.out_block_v) == (2, 32, 64)

    # Non-RDNA4 HIP targets stay on the generic conservative fallback without LDS-only fences.
    cdna = AcceleratorTarget("hip", "gfx942")
    assert triton_gdn._select_recurrent_schedule(cdna, 128).lds_only_fences is False
    assert (
        triton_gdn._select_chunk_schedule(
            cdna, dtype=torch.bfloat16, block_k=128, d_v=128
        ).lds_only_fences
        is False
    )


@pytest.mark.parametrize(
    "target",
    [
        *[GPUTarget("cuda", arch, 32) for arch in (80, 86, 89, 120, 121)],
        *[pytest.param(GPUTarget("hip", arch, 32), marks=_HIP) for arch in ("gfx1200", "gfx1201")],
    ],
    ids=lambda t: f"{t.backend}-{t.arch}",
)
def test_gdn_and_gate_kernels_compile_zero_spills(target: GPUTarget) -> None:
    for source, num_warps, num_stages, lds_only_fences in _gdn_zero_spill_specs(target):
        _assert_zero_spills(
            source,
            target=target,
            num_warps=num_warps,
            num_stages=num_stages,
            lds_only_fences=lds_only_fences,
        )

"""Contract, numerical, MTP replay, compiler, and CUDA Graph tests for GDN & gates."""

from __future__ import annotations

from dataclasses import dataclass, replace

import pytest
import torch
import triton
from torch._dynamo.testing import CompileCounterWithBackend

from piper_kernels._triton.targets import AcceleratorTarget
from piper_kernels.ops import (
    GraphWorkspace,
    Norm,
    causal_conv1d,
    gated_delta_net,
    softplus_decay_gates,
)
from piper_kernels.ops._recurrent._nvidia.backend import make_backend as make_nvidia_backend
from piper_kernels.ops._recurrent._nvidia.tuning import resolve_arch_tuning as resolve_nvidia_tuning
from piper_kernels.ops._recurrent.contracts import GDN_CHUNK_MIN_SEQ_LEN, GDN_FUSED_CONV_MAX_K
from piper_kernels.ops._recurrent.dispatch import launch_gated_delta_net
from piper_kernels.ops._recurrent.reference import (
    causal_conv1d_reference,
    gated_delta_net_reference,
    softplus_decay_gates_reference,
)

_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")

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
@pytest.mark.parametrize(
    ("dtype", "h_k", "h_v", "d_k", "d_v", "with_g", "use_l2norm", "seq_len"),
    [
        pytest.param(torch.bfloat16, 2, 6, 128, 128, True, True, 1, id="bf16-qwen4-t1"),
        pytest.param(torch.float16, 2, 6, 128, 128, True, True, 63, id="fp16-qwen4-t63"),
        pytest.param(torch.float32, 2, 6, 128, 128, True, True, 137, id="fp32-qwen4-t137"),
        pytest.param(torch.bfloat16, 2, 4, 64, 64, True, True, 4, id="bf16-gqa2-t4"),
        pytest.param(torch.float16, 2, 4, 64, 64, True, True, 64, id="fp16-gqa2-t64"),
        pytest.param(torch.float32, 2, 2, 48, 96, True, True, 1, id="fp32-asym48x96-t1"),
        pytest.param(torch.bfloat16, 2, 2, 48, 96, True, True, 65, id="bf16-asym48x96-t65"),
        pytest.param(torch.float16, 2, 4, 96, 80, True, True, 4, id="fp16-k96v80-t4"),
        pytest.param(torch.float32, 2, 4, 96, 80, True, True, 16, id="fp32-k96v80-t16"),
        pytest.param(torch.bfloat16, 2, 4, 64, 160, False, True, 16, id="bf16-nog-d160-t16"),
        pytest.param(torch.float32, 2, 4, 64, 160, False, True, 65, id="fp32-nog-d160-t65"),
        pytest.param(torch.float16, 2, 2, 64, 64, True, False, 1, id="fp16-nol2-t1"),
        pytest.param(torch.bfloat16, 2, 2, 64, 64, True, False, 64, id="bf16-nol2-t64"),
        pytest.param(torch.float32, 2, 2, 64, 64, True, False, 137, id="fp32-nol2-t137"),
    ],
)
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
    chunk_t = GDN_CHUNK_MIN_SEQ_LEN
    q_r = torch.ones((1, chunk_t, 1, 16), device=device, dtype=torch.float32)
    k_r = torch.ones((1, chunk_t, 1, 16), device=device, dtype=torch.float32) * (16**-0.5)
    v_r = torch.ones((1, chunk_t, 1, 16), device=device, dtype=torch.float32)
    b_r = torch.full((1, chunk_t, 1), 0.5, device=device, dtype=torch.float32)
    g_r = torch.full((1, chunk_t, 1), -1.0, device=device, dtype=torch.float32)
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
        chunk_t = GDN_CHUNK_MIN_SEQ_LEN
        q_c = torch.zeros((1, chunk_t, 1, 16), device=device, dtype=torch.float16)
        q_c[:, :, :, 0] = 1.0
        k_c = torch.zeros((1, chunk_t, 1, 16), device=device, dtype=torch.float16)
        k_c[0, 0, 0, 0] = 1.0
        k_c[0, 1, 0, 0] = 0.5
        k_c[0, 1, 0, 1] = 0.5
        v_c = torch.zeros((1, chunk_t, 1, 16), device=device, dtype=torch.float16)
        v_c[0, 0, 0, 0] = 49152.0
        v_c[0, 1, 0, 0] = -49152.0
        b_c = torch.ones((1, chunk_t, 1), device=device, dtype=torch.float32)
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
    gen0 = torch.Generator(device="cpu").manual_seed(784)
    a_log = (torch.randn((4,), generator=gen0) * 0.2).to(device=device, dtype=torch.float32)
    dt_bias = (torch.randn((4,), generator=gen0) * 0.2).to(device=device, dtype=torch.float32)
    nw = torch.randn((64,), generator=gen0).to(device=device, dtype=torch.bfloat16)
    ng = torch.randn((2, 5, 4, 64), generator=gen0).to(device=device, dtype=torch.bfloat16)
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
            norm=Norm.rms(nw_i, eps=1e-6, gate=ng_i, gate_type="silu"),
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
                norm=Norm.rms(nw, eps=1e-6, gate=ng_i, gate_type="silu"),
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
        Norm.rms(gate_type="gelu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="weight_offset requires weight"):
        Norm.rms(weight_offset=1.0)
    with pytest.raises(ValueError, match="eps must be non-negative"):
        Norm.rms(eps=-1e-6)
    with pytest.raises(ValueError, match="weight must have shape"):
        gated_delta_net(q, k, v, g, beta, norm=Norm.rms(torch.ones((32,), dtype=torch.float32)))
    with pytest.raises(ValueError, match="weight must have shape"):
        gated_delta_net(q, k, v, g, beta, norm=Norm.rms(torch.ones((2, 64), dtype=torch.float32)))
    with pytest.raises(ValueError, match="gate shape"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            norm=Norm.rms(gate=torch.randn((2, 4, 4, 32), dtype=torch.float32)),
        )
    with pytest.raises(ValueError, match="overlap"):
        gated_delta_net(q, k, v, g, beta, norm=Norm.rms(gate=overlap_v), state=overlap_state)
    with pytest.raises(RuntimeError, match="autograd"):
        gated_delta_net(q, k, v, g, beta, a_log=a_log.clone().requires_grad_(True))
    with pytest.raises(RuntimeError, match="autograd"):
        gated_delta_net(q, k, v, g, beta, norm=Norm.rms(nw_1d.clone().requires_grad_(True)))
    with pytest.raises(RuntimeError, match="autograd"):
        gated_delta_net(q, k, v, g, beta, norm=Norm.rms(gate=ng.clone().requires_grad_(True)))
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
        norm=Norm.rms(
            torch.empty((6, 96), device="meta", dtype=torch.bfloat16),
            eps=1e-6,
            weight_offset=1.0,
            gate=torch.empty((2, 5, 6, 96), device="meta", dtype=torch.bfloat16),
            gate_type="sigmoid",
        ),
        state=ms,
    )
    assert mo_fused.device.type == "meta"
    assert mo_fused.shape == (2, 5, 6, 96)
    assert mo_fused.dtype is torch.bfloat16


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "seq_len", "h_k", "h_v", "d_k", "d_v", "norm_mode", "gate_type", "with_dt_bias"),
    [
        pytest.param(torch.bfloat16, 1, 2, 4, 128, 128, "1d", "silu", True, id="bf16-t1-d128-1d"),
        pytest.param(torch.float16, 4, 2, 4, 128, 128, "1d", "silu", True, id="fp16-t4-d128-1d"),
        pytest.param(torch.float32, 65, 2, 4, 128, 128, "1d", "silu", True, id="fp32-t65-d128-1d"),
        pytest.param(
            torch.bfloat16, 4, 2, 4, 64, 64, "2d-offset", "sigmoid", False, id="bf16-t4-d64-2d"
        ),
        pytest.param(
            torch.float16, 16, 2, 4, 64, 64, "2d-offset", "sigmoid", False, id="fp16-t16-d64-2d"
        ),
        pytest.param(
            torch.float32, 1, 2, 4, 64, 64, "2d-offset", "sigmoid", False, id="fp32-t1-d64-2d"
        ),
        pytest.param(
            torch.bfloat16, 16, 2, 4, 64, 96, "weightless", "silu", True, id="bf16-t16-d96-wl"
        ),
        pytest.param(
            torch.float16, 65, 2, 4, 64, 96, "weightless", "silu", True, id="fp16-t65-d96-wl"
        ),
        pytest.param(
            torch.float32, 4, 2, 4, 64, 96, "weightless", "silu", True, id="fp32-t4-d96-wl"
        ),
        pytest.param(
            torch.bfloat16, 1, 2, 4, 64, 160, "1d-nogate", "silu", True, id="bf16-t1-d160-ng"
        ),
        pytest.param(
            torch.float16, 65, 2, 4, 64, 160, "1d-nogate", "silu", True, id="fp16-t65-d160-ng"
        ),
        pytest.param(
            torch.float32, 16, 2, 4, 64, 160, "1d-nogate", "silu", True, id="fp32-t16-d160-ng"
        ),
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

    norm_spec = Norm.rms(
        norm_weight,
        eps=1e-5,
        weight_offset=norm_offset,
        gate=norm_gate,
        gate_type=gt,
    )
    with torch.inference_mode():
        actual = gated_delta_net(
            q,
            k,
            v,
            a,
            b,
            a_log=a_log,
            dt_bias=dt_bias,
            norm=norm_spec,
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
            norm=norm_spec,
            state=state_ref,
            commit=True,
        )
    rtol, atol = _gdn_tol(dtype)
    # Chunked BF16 RMSNorm divides by per-head RMS (~0.15), amplifying ~0.005 WY rounding ~6x.
    out_rtol, out_atol = (
        (5e-2, 8e-2)
        if (dtype is torch.bfloat16 and seq_len >= GDN_CHUNK_MIN_SEQ_LEN)
        else (rtol, atol)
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
            norm=Norm.rms(nw, gate=ng),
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
            norm=Norm.rms(nw, gate=ng),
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
                norm=Norm.rms(nw, gate=ng),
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
                    norm=Norm.rms(nw, eps=1e-5, weight_offset=1.0, gate=ng, gate_type="silu"),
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
                    norm=Norm.rms(nw, eps=1e-5, weight_offset=1.0, gate=ng, gate_type="silu"),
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
            norm=Norm.rms(nw, eps=1e-5, weight_offset=1.0, gate=ng_c, gate_type="sigmoid"),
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
            norm=Norm.rms(nw, eps=1e-5, weight_offset=1.0, gate=ng_c, gate_type="sigmoid"),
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


def _record_triton_launches(fn: object) -> tuple[object, list[str]]:
    """Invoke ``fn()`` and capture launched Triton kernel names in order."""
    launched: list[str] = []
    jit_cls = triton.runtime.JITFunction
    orig_getitem = jit_cls.__getitem__

    def _wrapped_getitem(self: object, grid: object) -> object:
        runner = orig_getitem(self, grid)  # type: ignore[arg-type]

        def _launch(*args: object, **kwargs: object) -> object:
            launched.append(getattr(self, "__name__", str(self)))
            return runner(*args, **kwargs)

        return _launch

    jit_cls.__getitem__ = _wrapped_getitem  # type: ignore[method-assign]
    try:
        out = fn()  # type: ignore[operator]
    finally:
        jit_cls.__getitem__ = orig_getitem  # type: ignore[method-assign]
    return out, launched


def test_gdn_fused_conv_validation_and_meta() -> None:
    q, k, v, g, beta = _make_inputs(2, 1, 2, 4, 16, 16, device="cpu", dtype=torch.bfloat16)
    c_dim = 2 * 2 * 16 + 4 * 16
    cw = torch.randn(c_dim, 4, dtype=torch.bfloat16)
    cb = torch.randn(c_dim, dtype=torch.bfloat16)
    cs = torch.zeros(2, 4, c_dim, dtype=torch.bfloat16)
    cpos = torch.tensor([0, 3], dtype=torch.int32)
    state = torch.zeros(2, 4, 16, 16, dtype=torch.float32)

    with pytest.raises(ValueError, match="require conv_weight"):
        gated_delta_net(q, k, v, g, beta, conv_bias=cb)
    with pytest.raises(ValueError, match="require conv_weight"):
        gated_delta_net(q, k, v, g, beta, conv_state=cs, conv_state_pos=cpos)
    with pytest.raises(ValueError, match="conv_state requires conv_state_pos"):
        gated_delta_net(q, k, v, g, beta, conv_weight=cw, conv_state=cs)
    with pytest.raises(ValueError, match="conv_state_pos requires conv_state"):
        gated_delta_net(q, k, v, g, beta, conv_weight=cw, conv_state_pos=cpos)
    with pytest.raises(ValueError, match="ring_size >= 4"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            conv_weight=cw,
            conv_state=torch.zeros(2, 3, c_dim, dtype=torch.bfloat16),
            conv_state_pos=cpos,
        )
    # Combining conv_weight with pending_* is valid (speculative verify); on CPU it fails at
    # the GPU device gate before mutating any state buffer.
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            conv_weight=cw,
            pending_key=k.clone(),
            pending_value=v.clone(),
            pending_g=g.clone() if g is not None else None,
            pending_beta=beta.clone(),
            pending_len=torch.tensor([1, 1], dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="weight channels"):
        gated_delta_net(q, k, v, g, beta, conv_weight=torch.randn(c_dim + 4, 4, dtype=q.dtype))
    with pytest.raises(ValueError, match="conv_dilation must be >= 1"):
        gated_delta_net(q, k, v, g, beta, conv_weight=cw, conv_dilation=0)
    with pytest.raises(ValueError, match="conv_activation"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            conv_weight=cw,
            conv_activation="relu",  # type: ignore[arg-type]
        )

    # Storage overlap rejection before mutation.
    flat = torch.zeros(2 * 4 * c_dim + 2 * 4 * 16 * 16 * 2, dtype=torch.bfloat16)
    cs_alias = flat[: 2 * 4 * c_dim].view(2, 4, c_dim)
    st_alias = flat[: 2 * 4 * 16 * 16 * 2].view(torch.float32).view(2, 4, 16, 16)
    with pytest.raises(ValueError, match="must not overlap"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            state=st_alias,
            conv_weight=cw,
            conv_state=cs_alias,
            conv_state_pos=cpos,
        )

    # CPU rejection must happen before mutating state or conv_state.
    state_before = state.clone()
    cs_before = cs.clone()
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        gated_delta_net(
            q, k, v, g, beta, state=state, conv_weight=cw, conv_state=cs, conv_state_pos=cpos
        )
    assert torch.equal(state, state_before)
    assert torch.equal(cs, cs_before)

    # Meta device tracing succeeds.
    meta_out = gated_delta_net(
        torch.empty((2, 1, 2, 16), device="meta", dtype=torch.bfloat16),
        torch.empty((2, 1, 2, 16), device="meta", dtype=torch.bfloat16),
        torch.empty((2, 1, 4, 16), device="meta", dtype=torch.bfloat16),
        torch.empty((2, 1, 4), device="meta", dtype=torch.float32),
        torch.empty((2, 1, 4), device="meta", dtype=torch.float32),
        state=torch.empty((2, 4, 16, 16), device="meta", dtype=torch.float32),
        conv_weight=torch.empty((c_dim, 4), device="meta", dtype=torch.bfloat16),
        conv_bias=torch.empty((c_dim,), device="meta", dtype=torch.bfloat16),
        conv_state=torch.empty((2, 4, c_dim), device="meta", dtype=torch.bfloat16),
        conv_state_pos=torch.empty((2,), device="meta", dtype=torch.int32),
    )
    assert meta_out.shape == (2, 1, 4, 16)
    assert meta_out.device.type == "meta"

    # Interleaved PageCache-style AoS slab packing state + conv_state passes overlap check.
    state_bytes = 4 * 16 * 16 * 4
    conv_bytes = 4 * c_dim * 2
    stride_bytes = ((state_bytes + conv_bytes + 63) // 64) * 64
    aos_slab = torch.empty((2, stride_bytes), dtype=torch.uint8, device="meta")
    aos_state = aos_slab[:, :state_bytes].view(torch.float32).view(2, 4, 16, 16)
    aos_conv = (
        aos_slab[:, state_bytes : state_bytes + conv_bytes].view(torch.bfloat16).view(2, 4, c_dim)
    )
    aos_out = gated_delta_net(
        torch.empty((2, 1, 2, 16), device="meta", dtype=torch.bfloat16),
        torch.empty((2, 1, 2, 16), device="meta", dtype=torch.bfloat16),
        torch.empty((2, 1, 4, 16), device="meta", dtype=torch.bfloat16),
        torch.empty((2, 1, 4), device="meta", dtype=torch.float32),
        torch.empty((2, 1, 4), device="meta", dtype=torch.float32),
        state=aos_state,
        conv_weight=torch.empty((c_dim, 4), device="meta", dtype=torch.bfloat16),
        conv_state=aos_conv,
        conv_state_pos=torch.empty((2,), device="meta", dtype=torch.int32),
    )
    assert aos_out.shape == (2, 1, 4, 16)
    bad_conv = aos_slab[:, :conv_bytes].view(torch.bfloat16).view(2, 4, c_dim)
    with pytest.raises(ValueError, match="must not overlap"):
        gated_delta_net(
            torch.empty((2, 1, 2, 16), device="meta", dtype=torch.bfloat16),
            torch.empty((2, 1, 2, 16), device="meta", dtype=torch.bfloat16),
            torch.empty((2, 1, 4, 16), device="meta", dtype=torch.bfloat16),
            torch.empty((2, 1, 4), device="meta", dtype=torch.float32),
            torch.empty((2, 1, 4), device="meta", dtype=torch.float32),
            state=aos_state,
            conv_weight=torch.empty((c_dim, 4), device="meta", dtype=torch.bfloat16),
            conv_state=bad_conv,
            conv_state_pos=torch.empty((2,), device="meta", dtype=torch.int32),
        )


def _assert_conv_m1_launches(
    launched: list[str], *, kernel_size: int, dilation: int, with_norm: bool
) -> None:
    if kernel_size <= GDN_FUSED_CONV_MAX_K and dilation == 1:
        assert launched[0] == "gdn_recurrent_kernel", launched
        assert "causal_conv1d_step_kernel" not in launched, launched
        if not with_norm:
            assert launched == ["gdn_recurrent_kernel"], launched
    else:
        assert {"causal_conv1d_step_kernel", "gdn_recurrent_kernel"} <= set(launched), launched


def _run_unfused_conv_gdn(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dims: tuple[int, int, int, int],
    *,
    cw: torch.Tensor,
    cb: torch.Tensor,
    dilation: int,
    conv_state: torch.Tensor,
    conv_state_pos: torch.Tensor,
    gdn_kw: dict[str, object],
) -> torch.Tensor:
    h_k, h_v, d_k, d_v = dims
    batch, seq_len = qkv.shape[0], qkv.shape[1]
    qk_dim = h_k * d_k
    qkv_c = causal_conv1d(
        qkv,
        cw,
        cb,
        dilation=dilation,
        activation="silu",
        conv_state=conv_state,
        conv_state_pos=conv_state_pos,
        state_indices=gdn_kw["state_indices"],  # type: ignore[arg-type]
    )
    return gated_delta_net(
        qkv_c[:, :, :qk_dim].view(batch, seq_len, h_k, d_k),
        qkv_c[:, :, qk_dim : 2 * qk_dim].view(batch, seq_len, h_k, d_k),
        qkv_c[:, :, 2 * qk_dim :].view(batch, seq_len, h_v, d_v),
        a,
        b,
        **gdn_kw,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("h_k", "h_v", "d_k", "d_v", "dtype", "ring_size", "kernel_size", "dilation", "with_norm"),
    [
        (16, 32, 128, 128, torch.bfloat16, 4, 4, 1, False),
        (16, 48, 128, 128, torch.bfloat16, 4, 4, 1, True),
        (4, 8, 64, 64, torch.float16, 5, 4, 1, True),
        (2, 4, 48, 48, torch.float32, 10, 4, 3, False),
        (2, 4, 32, 32, torch.bfloat16, 1, 1, 1, False),
        (2, 4, 32, 32, torch.bfloat16, 10, 10, 1, False),
    ],
    ids=[
        "qwen4-35b-16x32-d128-bf16",
        "qwen4-16x48-d128-bf16-norm",
        "d64-fp16-nonpow2-ring5-norm",
        "odd-d48-fp32-dil3-ring10",
        "k1-stateless-ring1",
        "k10-fallback-ring10",
    ],
)
def test_gdn_fused_conv_m1_and_prefill_to_decode_parity(
    device: str,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
    dtype: torch.dtype,
    ring_size: int,
    kernel_size: int,
    dilation: int,
    with_norm: bool,
) -> None:
    torch.manual_seed(1900 + h_v + d_k + kernel_size)
    batch, total_t = 2, 24
    qk_dim, c_dim = h_k * d_k, 2 * h_k * d_k + h_v * d_v

    qkv_full = torch.randn(batch, total_t, c_dim, device=device, dtype=dtype) * 0.3
    a_full = torch.randn(batch, total_t, h_v, device=device, dtype=dtype) * 0.3
    b_full = torch.randn(batch, total_t, h_v, device=device, dtype=dtype) * 0.3
    a_log, dt_bias = (
        torch.randn(h_v, device=device, dtype=torch.float32) * 0.2,
        torch.randn(h_v, device=device, dtype=torch.float32) * 0.1,
    )
    cw, cb = (
        torch.randn(c_dim, 1, kernel_size, device=device, dtype=dtype) * 0.2,
        torch.randn(c_dim, device=device, dtype=dtype) * 0.05,
    )
    nw = torch.randn(d_v, device=device, dtype=dtype) * 0.2 if with_norm else None
    z_full = (
        torch.randn(batch, total_t, h_v, d_v, device=device, dtype=dtype) * 0.3
        if with_norm
        else None
    )

    state_pool = torch.zeros(4, h_v, d_k, d_v, device=device, dtype=torch.float32)
    conv_pool = torch.zeros(4, ring_size, c_dim, device=device, dtype=dtype)
    state_pool[1].fill_(2.5)
    conv_pool[1].fill_(1.75)
    state_ref, conv_ref = state_pool.clone(), conv_pool.clone()
    state_unfused, conv_unfused = state_pool.clone(), conv_pool.clone()
    state_indices = torch.tensor([2, -1], device=device, dtype=torch.int32)
    pos = torch.tensor([0, 5], device=device, dtype=torch.int32)
    atol, rtol = (1e-4, 1e-4) if dtype is torch.float32 else (2e-2, 2e-2)
    dims = (h_k, h_v, d_k, d_v)
    shared = {"a_log": a_log, "dt_bias": dt_bias, "state_indices": state_indices}
    conv_kw = {
        "conv_weight": cw,
        "conv_bias": cb,
        "conv_dilation": dilation,
        "conv_activation": "silu",
    }

    with torch.inference_mode():

        def _views(t0: int, t1: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            sl = qkv_full[:, t0:t1]
            return (
                sl[:, :, :qk_dim].view(batch, t1 - t0, h_k, d_k),
                sl[:, :, qk_dim : 2 * qk_dim].view(batch, t1 - t0, h_k, d_k),
                sl[:, :, 2 * qk_dim :].view(batch, t1 - t0, h_v, d_v),
            )

        q0, k0, v0 = _views(0, 20)
        z0 = z_full[:, :20] if z_full is not None else None
        norm0 = Norm.rms(nw, gate=z0) if with_norm else None
        out_pre = gated_delta_net(
            q0,
            k0,
            v0,
            a_full[:, :20],
            b_full[:, :20],
            norm=norm0,
            state=state_pool,
            conv_state=conv_pool,
            conv_state_pos=pos,
            **shared,
            **conv_kw,  # type: ignore[arg-type]
        )
        out_pre_ref = gated_delta_net_reference(
            q0,
            k0,
            v0,
            a_full[:, :20],
            b_full[:, :20],
            norm=norm0,
            state=state_ref,
            conv_state=conv_ref,
            conv_state_pos=pos,
            **shared,
            **conv_kw,  # type: ignore[arg-type]
        )
        torch.testing.assert_close(out_pre, out_pre_ref, atol=atol, rtol=rtol)
        assert torch.equal(conv_pool, conv_ref)
        _run_unfused_conv_gdn(
            qkv_full[:, :20],
            a_full[:, :20],
            b_full[:, :20],
            dims,
            cw=cw,
            cb=cb,
            dilation=dilation,
            conv_state=conv_unfused,
            conv_state_pos=pos,
            gdn_kw={**shared, "norm": norm0, "state": state_unfused},
        )

        step_pos = pos + 20
        for t in range(20, total_t):
            qt, kt, vt = _views(t, t + 1)
            zt = z_full[:, t : t + 1] if z_full is not None else None
            norm_t = Norm.rms(nw, gate=zt) if with_norm else None
            out_t, launched = _record_triton_launches(
                lambda q_=qt, k_=kt, v_=vt, n_=norm_t, t_=t, p_=step_pos: gated_delta_net(
                    q_,
                    k_,
                    v_,
                    a_full[:, t_ : t_ + 1],
                    b_full[:, t_ : t_ + 1],
                    norm=n_,
                    state=state_pool,
                    conv_state=conv_pool,
                    conv_state_pos=p_,
                    **shared,
                    **conv_kw,  # type: ignore[arg-type]
                )
            )
            _assert_conv_m1_launches(
                launched, kernel_size=kernel_size, dilation=dilation, with_norm=with_norm
            )

            out_t_ref = gated_delta_net_reference(
                qt,
                kt,
                vt,
                a_full[:, t : t + 1],
                b_full[:, t : t + 1],
                norm=norm_t,
                state=state_ref,
                conv_state=conv_ref,
                conv_state_pos=step_pos,
                **shared,
                **conv_kw,  # type: ignore[arg-type]
            )
            torch.testing.assert_close(out_t, out_t_ref, atol=atol, rtol=rtol)
            assert torch.equal(conv_pool, conv_ref)

            out_ut = _run_unfused_conv_gdn(
                qkv_full[:, t : t + 1],
                a_full[:, t : t + 1],
                b_full[:, t : t + 1],
                dims,
                cw=cw,
                cb=cb,
                dilation=dilation,
                conv_state=conv_unfused,
                conv_state_pos=step_pos,
                gdn_kw={**shared, "norm": norm_t, "state": state_unfused},
            )
            torch.testing.assert_close(out_t, out_ut, atol=atol, rtol=rtol)
            step_pos = step_pos + 1

        torch.testing.assert_close(state_pool, state_ref, atol=atol, rtol=rtol)
        for guard_buf, fill_val in ((state_pool[1], 2.5), (conv_pool[1], 1.75)):
            assert torch.equal(guard_buf, torch.full_like(guard_buf, fill_val))


@pytest.mark.parametrize("device", _DEVICES)
def test_gdn_fused_conv_multi_step_read_only_overflow_and_edge_modes(device: str) -> None:
    torch.manual_seed(1975)
    batch, h_k, h_v, d_k, d_v = 2, 4, 8, 64, 64
    c_dim = 2 * h_k * d_k + h_v * d_v
    cw = torch.randn(c_dim, 4, device=device, dtype=torch.bfloat16) * 0.2

    with torch.inference_mode():
        # 1. Multi-step commit=True on a tight ring (T=3, ring_size=4) uses 2-launch conv + GDN.
        q, k, v, _g, beta = _make_inputs(
            batch, 3, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, with_g=False
        )
        cs4 = torch.randn(batch, 4, c_dim, device=device, dtype=torch.bfloat16) * 0.2
        cs4_ref = cs4.clone()
        st = torch.randn(batch, h_v, d_k, d_v, device=device, dtype=torch.float32) * 0.1
        st_ref = st.clone()
        pos = torch.tensor([5, 7], device=device, dtype=torch.int32)
        out3, launched3 = _record_triton_launches(
            lambda: gated_delta_net(
                q,
                k,
                v,
                None,
                beta,
                state=st,
                conv_weight=cw,
                conv_state=cs4,
                conv_state_pos=pos,
                conv_activation=None,
            )
        )
        assert launched3 == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], launched3
        ref3 = gated_delta_net_reference(
            q,
            k,
            v,
            None,
            beta,
            state=st_ref,
            conv_weight=cw,
            conv_state=cs4_ref,
            conv_state_pos=pos,
            conv_activation=None,
        )
        torch.testing.assert_close(out3, ref3, atol=2e-2, rtol=2e-2)
        assert torch.equal(cs4, cs4_ref)
        torch.testing.assert_close(st, st_ref, atol=2e-2, rtol=2e-2)

        # 2. M=1 read-only commit=False -> 1 fused launch, leaves both states untouched!
        q4, k4, v4, g4, b4 = _make_inputs(
            batch, 4, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16
        )
        cs4_before = cs4.clone()
        st_before = st.clone()
        out_ro_m1, launched_ro_m1 = _record_triton_launches(
            lambda: gated_delta_net(
                q4[:, :1],
                k4[:, :1],
                v4[:, :1],
                g4[:, :1],
                b4[:, :1],
                state=st,
                commit=False,
                conv_weight=cw,
                conv_state=cs4,
                conv_state_pos=pos,
            )
        )
        assert launched_ro_m1 == ["gdn_recurrent_kernel"], launched_ro_m1
        ref_ro_m1 = gated_delta_net_reference(
            q4[:, :1],
            k4[:, :1],
            v4[:, :1],
            g4[:, :1],
            b4[:, :1],
            state=st.clone(),
            commit=False,
            conv_weight=cw,
            conv_state=cs4.clone(),
            conv_state_pos=pos,
        )
        torch.testing.assert_close(out_ro_m1, ref_ro_m1, atol=2e-2, rtol=2e-2)
        assert torch.equal(cs4, cs4_before)
        assert torch.equal(st, st_before)

        # 3. Multi-step commit=False (T=4, ring_size=4) -> 1 fused launch, leaves states untouched.
        out_ro, launched_ro = _record_triton_launches(
            lambda: gated_delta_net(
                q4,
                k4,
                v4,
                g4,
                b4,
                state=st,
                commit=False,
                conv_weight=cw,
                conv_state=cs4,
                conv_state_pos=pos,
            )
        )
        assert launched_ro == ["gdn_recurrent_kernel"], launched_ro
        ref_ro = gated_delta_net_reference(
            q4,
            k4,
            v4,
            g4,
            b4,
            state=st.clone(),
            commit=False,
            conv_weight=cw,
            conv_state=cs4.clone(),
            conv_state_pos=pos,
        )
        torch.testing.assert_close(out_ro, ref_ro, atol=2e-2, rtol=2e-2)
        assert torch.equal(cs4, cs4_before)
        assert torch.equal(st, st_before)

        # 4. Multi-step commit=True (T=4, ring_size=4 tight ring) uses 2-launch conv + GDN fallback.
        cs4_ref = cs4.clone()
        st_ref = st.clone()
        out_ov, launched_ov = _record_triton_launches(
            lambda: gated_delta_net(
                q4,
                k4,
                v4,
                g4,
                b4,
                state=st,
                commit=True,
                conv_weight=cw,
                conv_state=cs4,
                conv_state_pos=pos,
            )
        )
        assert launched_ov == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], launched_ov
        ref_ov = gated_delta_net_reference(
            q4,
            k4,
            v4,
            g4,
            b4,
            state=st_ref,
            commit=True,
            conv_weight=cw,
            conv_state=cs4_ref,
            conv_state_pos=pos,
        )
        torch.testing.assert_close(out_ov, ref_ov, atol=2e-2, rtol=2e-2)
        assert torch.equal(cs4, cs4_ref)
        torch.testing.assert_close(st, st_ref, atol=2e-2, rtol=2e-2)

        # 5. Stateless conv (conv_state=None, state=None) at M=1 -> 1 fused launch!
        out_sl, launched_sl = _record_triton_launches(
            lambda: gated_delta_net(
                q4[:, :1], k4[:, :1], v4[:, :1], g4[:, :1], b4[:, :1], conv_weight=cw
            )
        )
        assert launched_sl == ["gdn_recurrent_kernel"], launched_sl
        ref_sl = gated_delta_net_reference(
            q4[:, :1], k4[:, :1], v4[:, :1], g4[:, :1], b4[:, :1], conv_weight=cw
        )
        torch.testing.assert_close(out_sl, ref_sl, atol=2e-2, rtol=2e-2)

        # 6. Fused conv with use_qk_l2norm=False + RMSNorm stays fused cleanly.
        nw = torch.randn(d_v, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
        out_nl2, launched_nl2 = _record_triton_launches(
            lambda: gated_delta_net(
                q4[:, :1],
                k4[:, :1],
                v4[:, :1],
                g4[:, :1],
                b4[:, :1],
                use_qk_l2norm=False,
                norm=Norm.rms(nw, eps=1e-6),
                conv_weight=cw,
            )
        )
        assert launched_nl2[0] == "gdn_recurrent_kernel", launched_nl2
        assert "causal_conv1d_step_kernel" not in launched_nl2, launched_nl2
        ref_nl2 = gated_delta_net_reference(
            q4[:, :1],
            k4[:, :1],
            v4[:, :1],
            g4[:, :1],
            b4[:, :1],
            use_qk_l2norm=False,
            norm=Norm.rms(nw, eps=1e-6),
            conv_weight=cw,
        )
        torch.testing.assert_close(out_nl2, ref_nl2, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_gdn_fused_conv_fp32_weight_shiftreg_dtype_parity(device: str) -> None:
    """BF16 QKV with FP32 conv weights keeps shift-register history in activation dtype."""
    torch.manual_seed(1985)
    batch, seq_len, h_k, h_v, d_k, d_v = 2, 4, 4, 8, 64, 64
    c_dim = 2 * h_k * d_k + h_v * d_v
    q, k, v, g, beta = _make_inputs(
        batch, seq_len, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16
    )
    cw_fp32 = torch.randn(c_dim, 4, device=device, dtype=torch.float32) * 0.2
    cb_fp32 = torch.randn(c_dim, device=device, dtype=torch.float32) * 0.05

    with torch.inference_mode():
        # Stateless K=4 (conv_state=None): all history registers start from activation-dtype zeros.
        out_sl, launched_sl = _record_triton_launches(
            lambda: gated_delta_net(q, k, v, g, beta, conv_weight=cw_fp32, conv_bias=cb_fp32)
        )
        assert launched_sl == ["gdn_recurrent_kernel"], launched_sl
        ref_sl = gated_delta_net_reference(q, k, v, g, beta, conv_weight=cw_fp32, conv_bias=cb_fp32)
        torch.testing.assert_close(out_sl, ref_sl, atol=2e-2, rtol=2e-2)

        # Stateful K=3 (unused h0 slot must still initialize in activation dtype, not FP32).
        cs8 = torch.randn(batch, 8, c_dim, device=device, dtype=torch.bfloat16) * 0.2
        cs8_ref = cs8.clone()
        st = torch.randn(batch, h_v, d_k, d_v, device=device, dtype=torch.float32) * 0.1
        st_ref = st.clone()
        pos = torch.tensor([5, 7], device=device, dtype=torch.int32)
        out_k3, launched_k3 = _record_triton_launches(
            lambda: gated_delta_net(
                q,
                k,
                v,
                g,
                beta,
                state=st,
                conv_weight=cw_fp32[:, :3],
                conv_bias=cb_fp32,
                conv_state=cs8,
                conv_state_pos=pos,
            )
        )
        assert launched_k3 == ["gdn_recurrent_kernel"], launched_k3
        ref_k3 = gated_delta_net_reference(
            q,
            k,
            v,
            g,
            beta,
            state=st_ref,
            conv_weight=cw_fp32[:, :3],
            conv_bias=cb_fp32,
            conv_state=cs8_ref,
            conv_state_pos=pos,
        )
        torch.testing.assert_close(out_k3, ref_k3, atol=2e-2, rtol=2e-2)
        assert torch.equal(cs8, cs8_ref)
        torch.testing.assert_close(st, st_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_gdn_fused_conv_opcheck_and_compile(device: str) -> None:
    torch.manual_seed(1999)
    h_k, h_v, d_k, d_v = 8, 16, 128, 128
    c_dim = 2 * h_k * d_k + h_v * d_v
    cw = torch.randn(c_dim, 4, device=device, dtype=torch.bfloat16) * 0.2
    cb = torch.randn(c_dim, device=device, dtype=torch.bfloat16) * 0.05
    a_log = torch.randn(h_v, device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(h_v, device=device, dtype=torch.float32) * 0.1

    with torch.inference_mode():
        # 1. torch.library.opcheck on mutated (state, conv_state) custom_op schema.
        q_op, k_op, v_op, g_op, b_op = _make_inputs(
            2, 1, 2, 4, 32, 32, device=device, dtype=torch.bfloat16
        )
        c_op = 2 * 2 * 32 + 4 * 32
        cw_op = torch.randn(c_op, 4, device=device, dtype=torch.bfloat16) * 0.2
        cb_op = torch.randn(c_op, device=device, dtype=torch.bfloat16) * 0.05
        st_op = torch.zeros(2, 4, 32, 32, device=device, dtype=torch.float32)
        cs_op = torch.zeros(2, 4, c_op, device=device, dtype=torch.bfloat16)
        pos_op = torch.tensor([0, 3], device=device, dtype=torch.int32)
        torch.library.opcheck(
            torch.ops.piper_kernels.gated_delta_net.default,
            (
                q_op,
                k_op,
                v_op,
                g_op,
                b_op,
                None,
                True,
                1e-6,
                st_op.clone(),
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
                cw_op,
                cb_op,
                cs_op.clone(),
                pos_op,
                1,
                "silu",
            ),
        )

        # 2. torch.compile(fullgraph=True, dynamic=True) with dynamic seq_len & batch.
        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled_fn = torch.compile(
            lambda q_, k_, v_, a_, b_, st_, cs_, pos_: gated_delta_net(
                q_,
                k_,
                v_,
                a_,
                b_,
                a_log=a_log,
                dt_bias=dt_bias,
                state=st_,
                conv_weight=cw,
                conv_bias=cb,
                conv_state=cs_,
                conv_state_pos=pos_,
            ),
            backend=counter,
            fullgraph=True,
            dynamic=True,
        )
        # Verify single dynamic compilation across batch/seq >= 2 (avoiding PyTorch 0/1
        # dim specialization), then verify M=1 parity too.
        for idx_dyn, (batch_dyn, seq_dyn) in enumerate(((2, 3), (3, 2), (1, 1))):
            q_d, k_d, v_d, g_d, b_d = _make_inputs(
                batch_dyn, seq_dyn, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16
            )
            st_d = torch.zeros(batch_dyn, h_v, d_k, d_v, device=device, dtype=torch.float32)
            cs_d = torch.zeros(batch_dyn, 8, c_dim, device=device, dtype=torch.bfloat16)
            pos_d = torch.zeros(batch_dyn, device=device, dtype=torch.int32)
            st_ref = st_d.clone()
            cs_ref = cs_d.clone()
            if idx_dyn < 2:
                for t_mark in (q_d, k_d, v_d, g_d, b_d, st_d, cs_d, pos_d):
                    assert t_mark is not None
                    torch._dynamo.mark_dynamic(t_mark, 0)
                for t_mark in (q_d, k_d, v_d, g_d, b_d):
                    assert t_mark is not None
                    torch._dynamo.mark_dynamic(t_mark, 1)
            out_c = compiled_fn(q_d, k_d, v_d, g_d, b_d, st_d, cs_d, pos_d)
            out_r = gated_delta_net_reference(
                q_d,
                k_d,
                v_d,
                g_d,
                b_d,
                a_log=a_log,
                dt_bias=dt_bias,
                state=st_ref,
                conv_weight=cw,
                conv_bias=cb,
                conv_state=cs_ref,
                conv_state_pos=pos_d,
            )
            torch.testing.assert_close(out_c, out_r, atol=2e-2, rtol=2e-2)
            assert torch.equal(cs_d, cs_ref)
            if idx_dyn == 1:
                assert counter.frame_count == 1


@pytest.mark.parametrize("device", _DEVICES)
def test_gdn_fused_conv_single_graph_multi_step_replay(device: str) -> None:
    torch.manual_seed(2050)
    h_k, h_v, d_k, d_v = 8, 16, 128, 128
    qk_dim = h_k * d_k
    c_dim = 2 * qk_dim + h_v * d_v
    cw = torch.randn(c_dim, 4, device=device, dtype=torch.bfloat16) * 0.2
    cb = torch.randn(c_dim, device=device, dtype=torch.bfloat16) * 0.05
    a_log = torch.randn(h_v, device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(h_v, device=device, dtype=torch.float32) * 0.1

    with torch.inference_mode():
        static_qkv = torch.zeros(1, 1, c_dim, device=device, dtype=torch.bfloat16)
        static_a = torch.zeros(1, 1, h_v, device=device, dtype=torch.bfloat16)
        static_b = torch.zeros(1, 1, h_v, device=device, dtype=torch.bfloat16)
        static_state = torch.zeros(1, h_v, d_k, d_v, device=device, dtype=torch.float32)
        static_conv = torch.zeros(1, 4, c_dim, device=device, dtype=torch.bfloat16)
        static_pos = torch.zeros(1, device=device, dtype=torch.int32)
        static_out = torch.empty(1, 1, h_v, d_v, device=device, dtype=torch.bfloat16)

        def _graph_body() -> torch.Tensor:
            return gated_delta_net(
                static_qkv[:, :, :qk_dim].view(1, 1, h_k, d_k),
                static_qkv[:, :, qk_dim : 2 * qk_dim].view(1, 1, h_k, d_k),
                static_qkv[:, :, 2 * qk_dim :].view(1, 1, h_v, d_v),
                static_a,
                static_b,
                a_log=a_log,
                dt_bias=dt_bias,
                state=static_state,
                conv_weight=cw,
                conv_bias=cb,
                conv_state=static_conv,
                conv_state_pos=static_pos,
            )

        _graph_body()
        static_state.zero_()
        static_conv.zero_()
        static_pos.zero_()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out.copy_(_graph_body())
        static_state.zero_()
        static_conv.zero_()
        static_pos.zero_()

        ref_state = torch.zeros_like(static_state)
        ref_conv = torch.zeros(1, 4, c_dim, device=device, dtype=torch.bfloat16)
        for step in range(8):
            torch.manual_seed(2100 + step)
            qkv_step = torch.randn(1, 1, c_dim, device=device, dtype=torch.bfloat16) * 0.3
            a_step = torch.randn(1, 1, h_v, device=device, dtype=torch.bfloat16) * 0.3
            b_step = torch.randn(1, 1, h_v, device=device, dtype=torch.bfloat16) * 0.3
            static_qkv.copy_(qkv_step)
            static_a.copy_(a_step)
            static_b.copy_(b_step)
            static_pos.fill_(step)
            graph.replay()

            qkv_c = causal_conv1d(
                qkv_step, cw, cb, activation="silu", conv_state=ref_conv, conv_state_pos=static_pos
            )
            out_ref = gated_delta_net(
                qkv_c[:, :, :qk_dim].view(1, 1, h_k, d_k),
                qkv_c[:, :, qk_dim : 2 * qk_dim].view(1, 1, h_k, d_k),
                qkv_c[:, :, 2 * qk_dim :].view(1, 1, h_v, d_v),
                a_step,
                b_step,
                a_log=a_log,
                dt_bias=dt_bias,
                state=ref_state,
            )
            torch.testing.assert_close(static_out, out_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(static_state, ref_state, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("seq_len", "dims", "dtype", "ring_size", "kernel_size", "dilation", "with_norm"),
    [
        # Wide ring (ring_size >= state_len + seq_len) -> single-kernel inline commit!
        (6, (16, 32, 128, 128), torch.bfloat16, 16, 4, 1, False),
        (8, (16, 48, 128, 128), torch.bfloat16, 16, 4, 1, True),
        (4, (4, 8, 64, 64), torch.float16, 8, 4, 1, True),
        # Tight ring (ring_size < state_len + seq_len) -> fused verify (ro), 2-launch commit (rw).
        (6, (16, 32, 128, 128), torch.bfloat16, 4, 4, 1, True),
        (15, (4, 8, 128, 128), torch.bfloat16, 4, 4, 1, False),
        # Shift-register K=1, 2, 3 (tight + wide + non-pow2 rings).
        (4, (2, 4, 64, 64), torch.bfloat16, 1, 1, 1, False),
        (5, (2, 4, 64, 64), torch.bfloat16, 2, 2, 1, False),
        (5, (2, 4, 64, 64), torch.bfloat16, 7, 3, 1, False),
        # Fallback paths (K > 4, dilation > 1) and wide d_v > 256.
        (4, (4, 8, 64, 64), torch.float16, 5, 4, 1, True),
        (4, (2, 4, 64, 64), torch.bfloat16, 5, 5, 1, False),
        (3, (2, 4, 128, 128), torch.bfloat16, 8, 8, 1, False),
        (4, (2, 4, 48, 48), torch.float32, 10, 4, 3, False),
        (3, (2, 4, 64, 300), torch.bfloat16, 8, 4, 1, False),
    ],
    ids=[
        "m6-wide-ring16-qwen35b",
        "m8-wide-ring16-qwen48h-norm",
        "m4-d64-fp16-norm-wide-ring8",
        "m6-tight-ring4-qwen35b-norm",
        "m15-tight-ring4-boundary",
        "m4-k1-stateless",
        "m5-k2-tight-ring2",
        "m5-k3-wide-nonpow2-ring7",
        "m4-d64-fp16-norm-tight-ring5",
        "m4-k5-fallback-ring5",
        "m3-k8-fallback-d128-ring8",
        "m4-odd-d48-fp32-dil3-ring10",
        "m3-wide-dv300-wide-ring8",
    ],
)
def test_gdn_fused_conv_speculative_multi_step_parity(
    device: str,
    seq_len: int,
    dims: tuple[int, int, int, int],
    dtype: torch.dtype,
    ring_size: int,
    kernel_size: int,
    dilation: int,
    with_norm: bool,
) -> None:
    torch.manual_seed(3100 + seq_len * 17 + kernel_size * 7 + dilation)
    h_k, h_v, d_k, d_v = dims
    batch = 3
    c_dim = 2 * h_k * d_k + h_v * d_v
    state_len = (kernel_size - 1) * dilation
    tol = 2e-2 if dtype is torch.bfloat16 else (1e-2 if dtype is torch.float16 else 2e-4)

    q, k, v, a_raw, b_raw = _make_inputs(
        batch, seq_len, h_k, h_v, d_k, d_v, device=device, dtype=dtype
    )
    # Use mismatched state / conv_state slot pools plus negative & out-of-range guard indices.
    st0 = torch.randn(4, h_v, d_k, d_v, device=device, dtype=torch.float32) * 0.1
    cs0 = torch.randn(3, ring_size, c_dim, device=device, dtype=dtype) * 0.2
    common_kw: dict[str, object] = {
        "a_log": torch.randn(h_v, device=device, dtype=torch.float32) * 0.2,
        "dt_bias": torch.randn(h_v, device=device, dtype=torch.float32) * 0.1,
        "norm": (
            Norm.rms(
                torch.randn(d_v, device=device, dtype=dtype) * 0.25 + 1.0,
                eps=1e-6,
                gate=torch.randn(batch, seq_len, h_v, d_v, device=device, dtype=dtype) * 0.3,
            )
            if with_norm
            else None
        ),
        "state_indices": torch.tensor([1, 3, -1], device=device, dtype=torch.int32),
        "conv_weight": torch.randn(c_dim, kernel_size, device=device, dtype=dtype) * 0.2,
        "conv_bias": torch.randn(c_dim, device=device, dtype=dtype) * 0.05,
        "conv_state_pos": torch.tensor([ring_size + 2, 0, 5], device=device, dtype=torch.int32),
        "conv_dilation": dilation,
        "conv_activation": "silu",
    }

    can_fuse_ro = kernel_size <= GDN_FUSED_CONV_MAX_K and dilation == 1
    can_fuse_rw = can_fuse_ro and (state_len == 0 or ring_size >= state_len + seq_len)

    with torch.inference_mode():
        # 1. Speculative verify (commit=False): fused GDN kernel for K <= 4, dilation == 1.
        st_ro = st0.clone()
        cs_ro = cs0.clone()
        out_ro, launched_ro = _record_triton_launches(
            lambda: gated_delta_net(
                q,
                k,
                v,
                a_raw,
                b_raw,
                state=st_ro,
                conv_state=cs_ro,
                commit=False,
                **common_kw,  # type: ignore[arg-type]
            )
        )
        if can_fuse_ro:
            assert launched_ro[0] == "gdn_recurrent_kernel", launched_ro
            assert "causal_conv1d_step_kernel" not in launched_ro, launched_ro
            if not with_norm:
                assert launched_ro == ["gdn_recurrent_kernel"], launched_ro
        else:
            assert {"causal_conv1d_step_kernel", "gdn_recurrent_kernel"} <= set(launched_ro), (
                launched_ro
            )
        ref_ro = gated_delta_net_reference(
            q,
            k,
            v,
            a_raw,
            b_raw,
            state=st0.clone(),
            conv_state=cs0.clone(),
            commit=False,
            **common_kw,  # type: ignore[arg-type]
        )
        torch.testing.assert_close(out_ro, ref_ro, atol=tol, rtol=tol)
        assert torch.equal(st_ro, st0)
        assert torch.equal(cs_ro, cs0)

        # 2. Commit (commit=True): inline single-kernel when race-free, else 2-launch fallback.
        st_rw = st0.clone()
        cs_rw = cs0.clone()
        st_ref = st0.clone()
        cs_ref = cs0.clone()
        out_rw, launched_rw = _record_triton_launches(
            lambda: gated_delta_net(
                q,
                k,
                v,
                a_raw,
                b_raw,
                state=st_rw,
                conv_state=cs_rw,
                commit=True,
                **common_kw,  # type: ignore[arg-type]
            )
        )
        if can_fuse_rw:
            assert launched_rw[0] == "gdn_recurrent_kernel", launched_rw
            assert "causal_conv1d_step_kernel" not in launched_rw, launched_rw
            if not with_norm:
                assert launched_rw == ["gdn_recurrent_kernel"], launched_rw
        else:
            assert {"causal_conv1d_step_kernel", "gdn_recurrent_kernel"} <= set(launched_rw), (
                launched_rw
            )

        ref_rw = gated_delta_net_reference(
            q,
            k,
            v,
            a_raw,
            b_raw,
            state=st_ref,
            conv_state=cs_ref,
            commit=True,
            **common_kw,  # type: ignore[arg-type]
        )
        torch.testing.assert_close(out_rw, ref_rw, atol=tol, rtol=tol)
        torch.testing.assert_close(st_rw, st_ref, atol=tol, rtol=tol)
        assert torch.equal(cs_rw, cs_ref)


@pytest.mark.parametrize("device", _DEVICES)
def test_gdn_fused_conv_strided_qkv_parity(device: str) -> None:
    torch.manual_seed(3500)
    h_k, h_v, d_k, d_v = 8, 16, 128, 128
    c_dim = 2 * h_k * d_k + h_v * d_v
    seq_len = 6
    cb = torch.randn(c_dim, device=device, dtype=torch.bfloat16) * 0.05
    a_log = torch.randn(h_v, device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(h_v, device=device, dtype=torch.float32) * 0.1

    with torch.inference_mode():
        # Non-contiguous last-dim Q/K/V on fused inline commit and fallback.
        for ks, dil, rsz in ((4, 1, 16), (4, 2, 8)):
            cw_s = torch.randn(c_dim, ks, device=device, dtype=torch.bfloat16) * 0.2
            q_s = (
                torch.randn(1, h_k, d_k, seq_len, device=device, dtype=torch.bfloat16).permute(
                    0, 3, 1, 2
                )
                * 0.2
            )
            k_s = (
                torch.randn(1, h_k, d_k, seq_len, device=device, dtype=torch.bfloat16).permute(
                    0, 3, 1, 2
                )
                * 0.2
            )
            v_s = (
                torch.randn(1, h_v, d_v, seq_len, device=device, dtype=torch.bfloat16).permute(
                    0, 3, 1, 2
                )
                * 0.2
            )
            assert q_s.stride(-1) != 1
            assert v_s.stride(-1) != 1
            a_s = torch.randn(1, seq_len, h_v, device=device, dtype=torch.float32) * 0.3
            b_s = torch.randn(1, seq_len, h_v, device=device, dtype=torch.float32) * 0.3
            st_s = torch.randn(1, h_v, d_k, d_v, device=device, dtype=torch.float32) * 0.1
            cs_s = torch.randn(1, rsz, c_dim, device=device, dtype=torch.bfloat16) * 0.2
            pos_s = torch.tensor([2], device=device, dtype=torch.int32)
            st_ref, cs_ref = st_s.clone(), cs_s.clone()
            out_s = gated_delta_net(
                q_s,
                k_s,
                v_s,
                a_s,
                b_s,
                a_log=a_log,
                dt_bias=dt_bias,
                state=st_s,
                conv_weight=cw_s,
                conv_bias=cb,
                conv_state=cs_s,
                conv_state_pos=pos_s,
                conv_dilation=dil,
                commit=True,
            )
            ref_s = gated_delta_net_reference(
                q_s,
                k_s,
                v_s,
                a_s,
                b_s,
                a_log=a_log,
                dt_bias=dt_bias,
                state=st_ref,
                conv_weight=cw_s,
                conv_bias=cb,
                conv_state=cs_ref,
                conv_state_pos=pos_s,
                conv_dilation=dil,
                commit=True,
            )
            torch.testing.assert_close(out_s, ref_s, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(st_s, st_ref, atol=2e-2, rtol=2e-2)
            assert torch.equal(cs_s, cs_ref)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(("ring_size", "commit"), [(4, False), (4, True), (16, True)])
def test_gdn_fused_conv_speculative_cudagraph(device: str, ring_size: int, commit: bool) -> None:
    torch.manual_seed(3550 + ring_size * 3 + int(commit))
    h_k, h_v, d_k, d_v, seq_len = 8, 16, 128, 128, 6
    qk_dim = h_k * d_k
    c_dim = 2 * qk_dim + h_v * d_v
    norm_w = torch.randn(d_v, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    shared_kw: dict[str, object] = {
        "a_log": torch.randn(h_v, device=device, dtype=torch.float32) * 0.2,
        "dt_bias": torch.randn(h_v, device=device, dtype=torch.float32) * 0.1,
        "commit": commit,
        "conv_weight": torch.randn(c_dim, 4, device=device, dtype=torch.bfloat16) * 0.2,
        "conv_bias": torch.randn(c_dim, device=device, dtype=torch.bfloat16) * 0.05,
    }

    with torch.inference_mode():
        static_qkv = torch.zeros(1, seq_len, c_dim, device=device, dtype=torch.bfloat16)
        static_a = torch.zeros(1, seq_len, h_v, device=device, dtype=torch.float32)
        static_b = torch.zeros(1, seq_len, h_v, device=device, dtype=torch.float32)
        static_z = torch.zeros(1, seq_len, h_v, d_v, device=device, dtype=torch.bfloat16)
        static_state = torch.randn(1, h_v, d_k, d_v, device=device, dtype=torch.float32) * 0.1
        static_conv = torch.randn(1, ring_size, c_dim, device=device, dtype=torch.bfloat16) * 0.1
        static_pos = torch.zeros(1, device=device, dtype=torch.int32)
        static_out = torch.empty(1, seq_len, h_v, d_v, device=device, dtype=torch.bfloat16)

        def _body() -> torch.Tensor:
            return gated_delta_net(
                static_qkv[:, :, :qk_dim].view(1, seq_len, h_k, d_k),
                static_qkv[:, :, qk_dim : 2 * qk_dim].view(1, seq_len, h_k, d_k),
                static_qkv[:, :, 2 * qk_dim :].view(1, seq_len, h_v, d_v),
                static_a,
                static_b,
                norm=Norm.rms(norm_w, eps=1e-6, gate=static_z),
                state=static_state,
                conv_state=static_conv,
                conv_state_pos=static_pos,
                **shared_kw,  # type: ignore[arg-type]
            )

        st_init, cs_init = static_state.clone(), static_conv.clone()
        _body()
        static_state.copy_(st_init)
        static_conv.copy_(cs_init)
        static_pos.zero_()
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out.copy_(_body())
        static_state.copy_(st_init)
        static_conv.copy_(cs_init)
        static_pos.zero_()

        ref_state, ref_conv = st_init.clone(), cs_init.clone()
        for step in range(4):
            torch.manual_seed(3600 + step)
            static_qkv.copy_(torch.randn_like(static_qkv) * 0.25)
            static_a.copy_(torch.randn_like(static_a) * 0.25)
            static_b.copy_(torch.randn_like(static_b) * 0.25)
            static_z.copy_(torch.randn_like(static_z) * 0.25)
            static_pos.fill_(step * seq_len if commit else 0)
            graph.replay()

            ref_out = gated_delta_net_reference(
                static_qkv[:, :, :qk_dim].view(1, seq_len, h_k, d_k),
                static_qkv[:, :, qk_dim : 2 * qk_dim].view(1, seq_len, h_k, d_k),
                static_qkv[:, :, 2 * qk_dim :].view(1, seq_len, h_v, d_v),
                static_a,
                static_b,
                norm=Norm.rms(norm_w, eps=1e-6, gate=static_z),
                state=ref_state,
                conv_state=ref_conv,
                conv_state_pos=static_pos,
                **shared_kw,  # type: ignore[arg-type]
            )
            torch.testing.assert_close(static_out, ref_out, atol=2e-2, rtol=2e-2)
            if not commit:
                assert torch.equal(static_state, st_init)
                assert torch.equal(static_conv, cs_init)
        torch.testing.assert_close(static_state, ref_state, atol=2e-2, rtol=2e-2)
        assert torch.equal(static_conv, ref_conv)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("seq_len", "ring_size"),
    [(4, 8), (6, 16), (5, 9)],
    ids=["v4-ring8", "v6-ring16", "v5-nonpow2-ring9"],
)
def test_gdn_fused_conv_speculative_ring_prefix_preserved(
    device: str,
    seq_len: int,
    ring_size: int,
) -> None:
    """Fused inline conv commit writes every prefix token 0..V without overwriting prior taps."""
    torch.manual_seed(3700 + seq_len * 13 + ring_size)
    batch, h_k, h_v, d_k, d_v = 4, 4, 8, 64, 64
    qk_dim = h_k * d_k
    c_dim = 2 * qk_dim + h_v * d_v
    state_len = 3
    dtype = torch.float32

    # Build a full sequence, seed ring history from prefix tokens, then run fused commit=True.
    prefill_len = 5
    x_full = torch.randn(batch, prefill_len + seq_len + 1, c_dim, device=device, dtype=dtype) * 0.3
    cw = torch.randn(c_dim, 4, device=device, dtype=dtype) * 0.2
    cb = torch.randn(c_dim, device=device, dtype=dtype) * 0.05
    a_log = torch.randn(h_v, device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(h_v, device=device, dtype=torch.float32) * 0.1

    ring = torch.zeros(batch, ring_size, c_dim, device=device, dtype=dtype)
    pos = torch.tensor([0, 2, ring_size - 1, 7], device=device, dtype=torch.int32)
    with torch.inference_mode():
        y_conv_full = causal_conv1d(x_full, cw, cb, activation="silu")
        _ = causal_conv1d(
            x_full[:, :prefill_len],
            cw,
            cb,
            activation="silu",
            conv_state=ring,
            conv_state_pos=pos,
            commit=True,
        )
        pos = pos + prefill_len

        draft = x_full[:, prefill_len : prefill_len + seq_len]
        q = draft[:, :, :qk_dim].view(batch, seq_len, h_k, d_k)
        k = draft[:, :, qk_dim : 2 * qk_dim].view(batch, seq_len, h_k, d_k)
        v = draft[:, :, 2 * qk_dim :].view(batch, seq_len, h_v, d_v)
        a_raw = torch.randn(batch, seq_len, h_v, device=device, dtype=dtype) * 0.2
        b_raw = torch.randn(batch, seq_len, h_v, device=device, dtype=dtype) * 0.2
        st = torch.zeros(batch, h_v, d_k, d_v, device=device, dtype=torch.float32)

        ring_ref = ring.clone()
        st_ref = st.clone()
        out, launched = _record_triton_launches(
            lambda: gated_delta_net(
                q,
                k,
                v,
                a_raw,
                b_raw,
                a_log=a_log,
                dt_bias=dt_bias,
                state=st,
                conv_weight=cw,
                conv_bias=cb,
                conv_state=ring,
                conv_state_pos=pos,
                commit=True,
            )
        )
        assert launched == ["gdn_recurrent_kernel"], launched
        ref = gated_delta_net_reference(
            q,
            k,
            v,
            a_raw,
            b_raw,
            a_log=a_log,
            dt_bias=dt_bias,
            state=st_ref,
            conv_weight=cw,
            conv_bias=cb,
            conv_state=ring_ref,
            conv_state_pos=pos,
            commit=True,
        )
        torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(st, st_ref, atol=2e-4, rtol=2e-4)
        assert torch.equal(ring, ring_ref)

        # Verify every accepted prefix n_acc in [0, 1, 2, seq_len] yields exact next-token taps!
        accepted = [0, 1, min(2, seq_len), seq_len]
        next_pos = pos + torch.tensor(accepted, device=device, dtype=torch.int32)
        next_tok = torch.stack(
            [x_full[b, prefill_len + acc : prefill_len + acc + 1] for b, acc in enumerate(accepted)]
        )
        y_next = causal_conv1d(
            next_tok,
            cw,
            cb,
            activation="silu",
            conv_state=ring,
            conv_state_pos=next_pos,
            commit=False,
        )
        for b, acc in enumerate(accepted):
            assert ring_size >= state_len + seq_len
            torch.testing.assert_close(
                y_next[b, 0], y_conv_full[b, prefill_len + acc], atol=1e-5, rtol=1e-5
            )


def _split_packed_pending(
    pending_kv: torch.Tensor,
    pending_ab: torch.Tensor,
    h_k: int,
    h_v: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pk, pv = pending_kv.split((h_k, h_v), dim=2)
    pa, pb = pending_ab.split((h_v, h_v), dim=2)
    return pk, pv, pa, pb


def _split_qkv_views(
    qkv: torch.Tensor,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seq_len = qkv.shape[0], qkv.shape[1]
    qk_dim = h_k * d_k
    return (
        qkv[:, :, :qk_dim].view(batch, seq_len, h_k, d_k),
        qkv[:, :, qk_dim : 2 * qk_dim].view(batch, seq_len, h_k, d_k),
        qkv[:, :, 2 * qk_dim :].view(batch, seq_len, h_v, d_v),
    )


def _make_spec_verify_inputs(
    batch: int,
    seq_len: int,
    dims: tuple[int, int, int, int],
    *,
    device: str,
    dtype: torch.dtype,
    ring_size: int = 16,
    pend_cap: int = 6,
    seed: int = 4100,
    zero_state: bool = False,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    dict[str, object],
    torch.Tensor,
]:
    """Build ``(inputs, states, layer_kw, norm_weight)`` for fused speculative-verify tests."""
    h_k, h_v, d_k, d_v = dims
    c_dim = 2 * h_k * d_k + h_v * d_v
    torch.manual_seed(seed)
    inputs = (
        torch.randn(batch, seq_len, c_dim, device=device, dtype=dtype) * 0.25,
        torch.randn(batch, seq_len, h_v, device=device, dtype=torch.float32) * 0.25,
        torch.randn(batch, seq_len, h_v, device=device, dtype=torch.float32) * 0.25,
        torch.randn(batch, seq_len, h_v, d_v, device=device, dtype=dtype) * 0.25,
    )
    scale = 0.0 if zero_state else 0.1
    states = (
        torch.randn(batch, h_v, d_k, d_v, device=device, dtype=torch.float32) * scale,
        torch.randn(batch, ring_size, c_dim, device=device, dtype=dtype) * scale,
        torch.randn(batch, pend_cap, h_k + h_v, d_k, device=device, dtype=dtype) * scale,
        torch.randn(batch, pend_cap, 2 * h_v, device=device, dtype=torch.float32) * scale,
    )
    norm_weight = torch.randn(d_v, device=device, dtype=dtype) * 0.2 + 1.0
    layer_kw: dict[str, object] = {
        "a_log": torch.randn(h_v, device=device, dtype=torch.float32) * 0.2,
        "dt_bias": torch.randn(h_v, device=device, dtype=torch.float32) * 0.1,
        "conv_weight": torch.randn(c_dim, 4, device=device, dtype=dtype) * 0.2,
        "conv_bias": torch.randn(c_dim, device=device, dtype=dtype) * 0.05,
    }
    return inputs, states, layer_kw, norm_weight


def _uninterrupted_spec_truth(
    qkv_full: torch.Tensor,
    a_full: torch.Tensor,
    b_full: torch.Tensor,
    z_full: torch.Tensor,
    dims: tuple[int, int, int, int],
    layer_kw: dict[str, object],
    norm_weight: torch.Tensor,
) -> torch.Tensor:
    h_k, h_v, d_k, d_v = dims
    cw = layer_kw["conv_weight"]
    cb = layer_kw["conv_bias"]
    assert isinstance(cw, torch.Tensor)
    assert isinstance(cb, torch.Tensor)
    qkv_conv = causal_conv1d_reference(qkv_full, cw, cb, activation="silu")
    q_tr, k_tr, v_tr = _split_qkv_views(qkv_conv, h_k, h_v, d_k, d_v)
    return gated_delta_net_reference(
        q_tr,
        k_tr,
        v_tr,
        a_full,
        b_full,
        a_log=layer_kw["a_log"],  # type: ignore[arg-type]
        dt_bias=layer_kw["dt_bias"],  # type: ignore[arg-type]
        norm=Norm.rms(norm_weight, eps=1e-6, gate=z_full),
    )


def test_gdn_update_pending_validation() -> None:
    """CPU validation contract checks for fused speculative verify ``update_pending=True``."""
    batch, seq_len, h_k, h_v, d_k, d_v = 2, 4, 2, 4, 16, 16
    pend_cap, ring_size = 6, 8
    c_dim = 2 * h_k * d_k + h_v * d_v
    q, k, v, g, beta = _make_inputs(
        batch, seq_len, h_k, h_v, d_k, d_v, device="cpu", dtype=torch.bfloat16
    )
    assert g is not None
    cw = torch.randn(c_dim, 4, dtype=torch.bfloat16)
    cb = torch.randn(c_dim, dtype=torch.bfloat16)
    cs = torch.zeros(batch, ring_size, c_dim, dtype=torch.bfloat16)
    cpos = torch.tensor([0, 3], dtype=torch.int32)
    state = torch.zeros(batch, h_v, d_k, d_v, dtype=torch.float32)
    pk = torch.zeros(batch, pend_cap, h_k, d_k, dtype=torch.bfloat16)
    pv = torch.zeros(batch, pend_cap, h_v, d_v, dtype=torch.bfloat16)
    pg = torch.zeros(batch, pend_cap, h_v, dtype=torch.float32)
    pb = torch.zeros(batch, pend_cap, h_v, dtype=torch.float32)
    plen = torch.tensor([0, 2], dtype=torch.int32)

    with pytest.raises(TypeError, match="update_pending must be a bool"):
        gated_delta_net(q, k, v, g, beta, commit=False, update_pending=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="update_pending=True requires commit=False"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
            commit=True,
            update_pending=True,
        )
    with pytest.raises(ValueError, match="update_pending=True requires pending_key"):
        gated_delta_net(q, k, v, g, beta, commit=False, update_pending=True)
    with pytest.raises(ValueError, match="pending capacity"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            pending_key=pk[:, :3],
            pending_value=pv[:, :3],
            pending_g=pg[:, :3],
            pending_beta=pb[:, :3],
            pending_len=plen,
            commit=False,
            update_pending=True,
        )
    with pytest.raises(
        ValueError, match=r"ring conv_state size \(6\) must be >= state_len \+ seq_len \(7\)"
    ):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            conv_weight=cw,
            conv_state=torch.zeros(batch, 6, c_dim, dtype=torch.bfloat16),
            conv_state_pos=cpos,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
            commit=False,
            update_pending=True,
        )
    with pytest.raises(ValueError, match=r"broadcast \(stride 0\)"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            pending_key=pk[:, :1].expand(batch, pend_cap, h_k, d_k),
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
            commit=False,
            update_pending=True,
        )
    # Self-overlapping non-zero strides across active dims must be rejected for in-place writeback.
    alias_buf = torch.zeros(batch * pend_cap * h_k * d_k, dtype=torch.bfloat16)
    aliased_pk = alias_buf.as_strided(
        (batch, pend_cap, h_k, d_k),
        (1, h_k * d_k, d_k, 1),
    )
    with pytest.raises(ValueError, match="self-overlapping strides"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            pending_key=aliased_pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
            commit=False,
            update_pending=True,
        )
    with pytest.raises(ValueError, match="must not overlap"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            pending_key=k,
            pending_value=pv[:, :seq_len],
            pending_g=pg[:, :seq_len],
            pending_beta=pb[:, :seq_len],
            pending_len=plen,
            commit=False,
            update_pending=True,
        )
    with pytest.raises(ValueError, match="must not overlap"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            pending_key=pk,
            pending_value=pv,
            pending_g=pb,
            pending_beta=pb,
            pending_len=plen,
            commit=False,
            update_pending=True,
        )
    with torch.inference_mode():
        pk_inf = pk.clone()
    with pytest.raises(RuntimeError, match="inference tensor pending_key"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            pending_key=pk_inf,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
            commit=False,
            update_pending=True,
        )

    # CPU rejection happens before mutating state, conv_state, or any pending_* buffer.
    state_before, cs_before = state.clone(), cs.clone()
    pk_before, pv_before, pg_before, pb_before = pk.clone(), pv.clone(), pg.clone(), pb.clone()
    with pytest.raises(ValueError, match="requires a supported CUDA or ROCm GPU"):
        gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            state=state,
            conv_weight=cw,
            conv_bias=cb,
            conv_state=cs,
            conv_state_pos=cpos,
            pending_key=pk,
            pending_value=pv,
            pending_g=pg,
            pending_beta=pb,
            pending_len=plen,
            commit=False,
            update_pending=True,
        )
    assert torch.equal(state, state_before)
    assert torch.equal(cs, cs_before)
    assert torch.equal(pk, pk_before)
    assert torch.equal(pv, pv_before)
    assert torch.equal(pg, pg_before)
    assert torch.equal(pb, pb_before)


def test_gdn_update_pending_meta_and_dynamic_compile() -> None:
    """Packed ``pending_kv``/``pending_ab`` views trace cleanly on meta and dynamic compile."""
    batch, seq_len, h_k, h_v, d_k, d_v = 2, 4, 2, 4, 16, 16
    pend_cap, ring_size = 6, 8
    c_dim = 2 * h_k * d_k + h_v * d_v
    m_cw = torch.empty((c_dim, 4), device="meta", dtype=torch.bfloat16)
    m_cb = torch.empty((c_dim,), device="meta", dtype=torch.bfloat16)
    m_alog = torch.empty((h_v,), device="meta", dtype=torch.float32)
    m_dt = torch.empty((h_v,), device="meta", dtype=torch.float32)
    m_nw = torch.empty((d_v,), device="meta", dtype=torch.bfloat16)
    m_pkv = torch.empty((batch, pend_cap, h_k + h_v, d_k), device="meta", dtype=torch.bfloat16)
    m_pab = torch.empty((batch, pend_cap, 2 * h_v), device="meta", dtype=torch.float32)
    m_pk, m_pv, m_pg, m_pb = _split_packed_pending(m_pkv, m_pab, h_k, h_v)

    for m_seq, with_g in ((seq_len, True), (seq_len, False), (0, True)):
        m_out = gated_delta_net(
            torch.empty((batch, m_seq, h_k, d_k), device="meta", dtype=torch.bfloat16),
            torch.empty((batch, m_seq, h_k, d_k), device="meta", dtype=torch.bfloat16),
            torch.empty((batch, m_seq, h_v, d_v), device="meta", dtype=torch.bfloat16),
            torch.empty((batch, m_seq, h_v), device="meta", dtype=torch.float32)
            if with_g
            else None,
            torch.empty((batch, m_seq, h_v), device="meta", dtype=torch.float32),
            a_log=m_alog if with_g else None,
            dt_bias=m_dt if with_g else None,
            norm=Norm.rms(
                m_nw,
                eps=1e-6,
                gate=torch.empty((batch, m_seq, h_v, d_v), device="meta", dtype=torch.bfloat16),
            ),
            state=torch.empty((batch, h_v, d_k, d_v), device="meta", dtype=torch.float32),
            conv_weight=m_cw,
            conv_bias=m_cb,
            conv_state=torch.empty((batch, ring_size, c_dim), device="meta", dtype=torch.bfloat16),
            conv_state_pos=torch.empty((batch,), device="meta", dtype=torch.int32),
            pending_key=m_pk,
            pending_value=m_pv,
            pending_g=m_pg if with_g else None,
            pending_beta=m_pb,
            pending_len=torch.empty((batch,), device="meta", dtype=torch.int32),
            commit=False,
            update_pending=True,
        )
        assert m_out.shape == (batch, m_seq, h_v, d_v)
        assert m_out.device.type == "meta"

    torch.compiler.reset()
    counter = CompileCounterWithBackend("aot_eager")
    compiled_meta = torch.compile(
        lambda q_, k_, v_, a_, b_, z_, st_, cs_, cp_, pkv_, pab_, pl_: gated_delta_net(
            q_,
            k_,
            v_,
            a_,
            b_,
            a_log=m_alog,
            dt_bias=m_dt,
            norm=Norm.rms(m_nw, eps=1e-6, gate=z_),
            state=st_,
            conv_weight=m_cw,
            conv_bias=m_cb,
            conv_state=cs_,
            conv_state_pos=cp_,
            pending_key=pkv_.split((h_k, h_v), dim=2)[0],
            pending_value=pkv_.split((h_k, h_v), dim=2)[1],
            pending_g=pab_.split((h_v, h_v), dim=2)[0],
            pending_beta=pab_.split((h_v, h_v), dim=2)[1],
            pending_len=pl_,
            commit=False,
            update_pending=True,
        ),
        backend=counter,
        fullgraph=True,
        dynamic=True,
    )
    with torch.inference_mode():
        for dyn_b, dyn_t in ((2, 4), (3, 6)):
            mq = torch.empty((dyn_b, dyn_t, h_k, d_k), device="meta", dtype=torch.bfloat16)
            mk = torch.empty((dyn_b, dyn_t, h_k, d_k), device="meta", dtype=torch.bfloat16)
            mv = torch.empty((dyn_b, dyn_t, h_v, d_v), device="meta", dtype=torch.bfloat16)
            ma = torch.empty((dyn_b, dyn_t, h_v), device="meta", dtype=torch.float32)
            mb = torch.empty((dyn_b, dyn_t, h_v), device="meta", dtype=torch.float32)
            mz = torch.empty((dyn_b, dyn_t, h_v, d_v), device="meta", dtype=torch.bfloat16)
            mst = torch.empty((dyn_b, h_v, d_k, d_v), device="meta", dtype=torch.float32)
            mcs = torch.empty((dyn_b, 16, c_dim), device="meta", dtype=torch.bfloat16)
            mcp = torch.empty((dyn_b,), device="meta", dtype=torch.int32)
            mpkv = torch.empty((dyn_b, 8, h_k + h_v, d_k), device="meta", dtype=torch.bfloat16)
            mpab = torch.empty((dyn_b, 8, 2 * h_v), device="meta", dtype=torch.float32)
            mpl = torch.empty((dyn_b,), device="meta", dtype=torch.int32)
            for t_m in (mq, mk, mv, ma, mb, mz, mst, mcs, mcp, mpkv, mpab, mpl):
                torch._dynamo.mark_dynamic(t_m, 0)
            for t_m in (mq, mk, mv, ma, mb, mz):
                torch._dynamo.mark_dynamic(t_m, 1)
            out_m = compiled_meta(mq, mk, mv, ma, mb, mz, mst, mcs, mcp, mpkv, mpab, mpl)
            assert out_m.shape == (dyn_b, dyn_t, h_v, d_v)
    assert counter.frame_count == 1


def test_gdn_speculative_verify_reference_multi_round() -> None:
    """Multi-round speculative verify reference matches uninterrupted conv + GDN ground truth."""
    batch, h_k, h_v, d_k, d_v = 3, 2, 6, 16, 16
    prefill_len, verify_len, total_len = 5, 5, 22
    (
        (qkv_full, a_full, b_full, z_full),
        (state, conv_ring, pending_kv, pending_ab),
        layer_kw,
        norm_w,
    ) = _make_spec_verify_inputs(
        batch,
        total_len,
        (h_k, h_v, d_k, d_v),
        device="cpu",
        dtype=torch.float32,
        pend_cap=verify_len,
        seed=4100,
        zero_state=True,
    )
    out_truth = _uninterrupted_spec_truth(
        qkv_full, a_full, b_full, z_full, (h_k, h_v, d_k, d_v), layer_kw, norm_w
    )

    pk, pv, pa, pb = _split_packed_pending(pending_kv, pending_ab, h_k, h_v)
    q_pf, k_pf, v_pf = _split_qkv_views(qkv_full[:, :prefill_len], h_k, h_v, d_k, d_v)
    out_pf = gated_delta_net_reference(
        q_pf,
        k_pf,
        v_pf,
        a_full[:, :prefill_len],
        b_full[:, :prefill_len],
        norm=Norm.rms(norm_w, eps=1e-6, gate=z_full[:, :prefill_len]),
        state=state,
        conv_state=conv_ring,
        conv_state_pos=torch.zeros(batch, dtype=torch.int32),
        commit=True,
        **layer_kw,  # type: ignore[arg-type]
    )
    torch.testing.assert_close(out_pf, out_truth[:, :prefill_len], atol=1e-5, rtol=1e-5)

    cursors = [prefill_len] * batch
    pending_len = torch.zeros(batch, dtype=torch.int32)
    for round_acc in ([0, 2, 5], [3, 1, 4], [2, 3, 1]):
        qkv_step = torch.stack([qkv_full[b, c : c + verify_len] for b, c in enumerate(cursors)])
        a_step = torch.stack([a_full[b, c : c + verify_len] for b, c in enumerate(cursors)])
        b_step = torch.stack([b_full[b, c : c + verify_len] for b, c in enumerate(cursors)])
        z_step = torch.stack([z_full[b, c : c + verify_len] for b, c in enumerate(cursors)])
        q_s, k_s, v_s = _split_qkv_views(qkv_step, h_k, h_v, d_k, d_v)
        out_v = gated_delta_net_reference(
            q_s,
            k_s,
            v_s,
            a_step,
            b_step,
            norm=Norm.rms(norm_w, eps=1e-6, gate=z_step),
            state=state,
            conv_state=conv_ring,
            conv_state_pos=torch.tensor(cursors, dtype=torch.int32),
            pending_key=pk,
            pending_value=pv,
            pending_g=pa,
            pending_beta=pb,
            pending_len=pending_len,
            commit=False,
            update_pending=True,
            **layer_kw,  # type: ignore[arg-type]
        )
        for b, c in enumerate(cursors):
            torch.testing.assert_close(
                out_v[b], out_truth[b, c : c + verify_len], atol=1e-5, rtol=1e-5
            )
            cursors[b] = c + round_acc[b]
        pending_len = torch.tensor(round_acc, dtype=torch.int32)


def test_gdn_speculative_verify_reference_edge_modes() -> None:
    """CPU reference ``update_pending=True`` handles stateless, no-g, seq_len=0, and guard slots."""
    torch.manual_seed(4150)
    batch, h_k, h_v, d_k, d_v, verify_len = 3, 2, 6, 16, 16, 5
    q0, k0, v0, _g, b0 = _make_inputs(
        batch, 3, h_k, h_v, d_k, d_v, device="cpu", dtype=torch.float32, with_g=False
    )
    pk2 = torch.zeros(batch, verify_len, h_k, d_k, dtype=torch.float32)
    pv2 = torch.zeros(batch, verify_len, h_v, d_v, dtype=torch.float32)
    pb2 = torch.zeros(batch, verify_len, h_v, dtype=torch.float32)
    out_nog = gated_delta_net_reference(
        q0,
        k0,
        v0,
        None,
        b0,
        state=None,
        pending_key=pk2,
        pending_value=pv2,
        pending_g=None,
        pending_beta=pb2,
        pending_len=torch.zeros(batch, dtype=torch.int32),
        commit=False,
        update_pending=True,
    )
    assert out_nog.shape == (batch, 3, h_v, d_v)
    assert torch.equal(pk2[:, :3], k0)
    assert torch.equal(pv2[:, :3], v0)
    assert torch.equal(pb2[:, :3], b0)

    pk2_before = pk2.clone()
    out_empty = gated_delta_net_reference(
        q0[:, :0],
        k0[:, :0],
        v0[:, :0],
        None,
        b0[:, :0],
        state=None,
        pending_key=pk2,
        pending_value=pv2,
        pending_g=None,
        pending_beta=pb2,
        pending_len=torch.tensor([1, 2, 0], dtype=torch.int32),
        commit=False,
        update_pending=True,
    )
    assert out_empty.shape == (batch, 0, h_v, d_v)
    assert torch.equal(pk2, pk2_before)

    pool = torch.zeros(2, h_v, d_k, d_v, dtype=torch.float32)
    pool[0].fill_(3.25)
    gated_delta_net_reference(
        q0,
        k0,
        v0,
        None,
        b0,
        state=pool,
        state_indices=torch.tensor([1, -1, 5], dtype=torch.int32),
        pending_key=pk2,
        pending_value=pv2,
        pending_g=None,
        pending_beta=pb2,
        pending_len=torch.tensor([2, 2, 2], dtype=torch.int32),
        commit=False,
        update_pending=True,
    )
    assert torch.equal(pool[0], torch.full_like(pool[0], 3.25))


@dataclass(frozen=True, slots=True)
class _SpecVerifyCase:
    seq_len: int
    dims: tuple[int, int, int, int]
    dtype: torch.dtype
    ring_size: int
    with_conv: bool = True
    with_norm: bool = True
    with_g: bool = True
    use_l2norm: bool = True
    packed_pending: bool = True
    use_state: bool = True


def _make_pending_buffers(
    batch: int,
    pend_cap: int,
    dims: tuple[int, int, int, int],
    *,
    device: str,
    dtype: torch.dtype,
    with_g: bool,
    packed: bool,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor],
]:
    h_k, h_v, d_k, d_v = dims
    if packed and d_k == d_v:
        pkv0 = torch.randn(batch, pend_cap, h_k + h_v, d_k, device=device, dtype=dtype) * 0.2
        pab0 = torch.randn(batch, pend_cap, 2 * h_v, device=device, dtype=torch.float32) * 0.2
        pk_a, pv_a, pg_a, pb_a = _split_packed_pending(pkv0.clone(), pab0.clone(), h_k, h_v)
        pk_r, pv_r, pg_r, pb_r = _split_packed_pending(pkv0.clone(), pab0.clone(), h_k, h_v)
    else:
        pk_a = torch.randn(batch, pend_cap, h_k, d_k, device=device, dtype=dtype) * 0.2
        pv_a = torch.randn(batch, pend_cap, h_v, d_v, device=device, dtype=dtype) * 0.2
        pg_a = torch.randn(batch, pend_cap, h_v, device=device, dtype=torch.float32) * 0.2
        pb_a = torch.randn(batch, pend_cap, h_v, device=device, dtype=torch.float32) * 0.2
        pk_r, pv_r, pg_r, pb_r = pk_a.clone(), pv_a.clone(), pg_a.clone(), pb_a.clone()
    return (
        (pk_a, pv_a, pg_a if with_g else None, pb_a),
        (pk_r, pv_r, pg_r if with_g else None, pb_r),
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            _SpecVerifyCase(6, (16, 32, 128, 128), torch.bfloat16, 16),
            id="qwen4-bf16-t6-packed-norm",
        ),
        pytest.param(
            _SpecVerifyCase(1, (4, 8, 128, 128), torch.bfloat16, 8),
            id="m1-bf16-t1-norm",
        ),
        pytest.param(
            _SpecVerifyCase(4, (4, 8, 128, 128), torch.float16, 11, packed_pending=False),
            id="fp16-t4-nonpow2-ring11-norm",
        ),
        pytest.param(
            _SpecVerifyCase(2, (2, 4, 64, 96), torch.float32, 8, packed_pending=False),
            id="fp32-t2-nonpow2-dv96-norm",
        ),
        pytest.param(
            _SpecVerifyCase(4, (4, 4, 64, 32), torch.bfloat16, 8, packed_pending=False),
            id="gqa1-single-cta-bar-none",
        ),
        pytest.param(
            _SpecVerifyCase(6, (4, 4, 128, 128), torch.bfloat16, 16),
            id="gqa1-split-v-norm",
        ),
        pytest.param(
            _SpecVerifyCase(
                4,
                (2, 4, 64, 64),
                torch.bfloat16,
                8,
                with_norm=False,
                with_g=False,
                use_l2norm=False,
                packed_pending=False,
            ),
            id="no-g-no-l2norm",
        ),
        pytest.param(
            _SpecVerifyCase(6, (4, 8, 128, 128), torch.bfloat16, 0, with_conv=False),
            id="no-conv-update-pending",
        ),
        pytest.param(
            _SpecVerifyCase(20, (4, 8, 64, 64), torch.bfloat16, 32),
            id="chunked-fallback-t20",
        ),
        pytest.param(
            _SpecVerifyCase(4, (2, 4, 64, 64), torch.bfloat16, 8, use_state=False),
            id="stateless-update-pending",
        ),
    ],
)
def test_gdn_speculative_verify_fused_parity(device: str, case: _SpecVerifyCase) -> None:
    """Verify fused conv1d + pending replay + GDN + conv commit + pending writeback + norm."""
    h_k, h_v, d_k, d_v = case.dims
    seq_len, dtype, ring_size = case.seq_len, case.dtype, case.ring_size
    torch.manual_seed(4200 + seq_len * 13 + h_v * 7 + d_v)
    batch, pend_cap = 3, max(seq_len + 2, 6)
    c_dim = 2 * h_k * d_k + h_v * d_v
    tol = 2.5e-2 if dtype is torch.bfloat16 else (1e-2 if dtype is torch.float16 else 2e-4)

    q, k, v, a_raw, b_raw = _make_inputs(
        batch,
        seq_len,
        h_k,
        h_v,
        d_k,
        d_v,
        device=device,
        dtype=dtype,
        with_g=case.with_g,
        seed=4300 + seq_len + d_v,
    )
    if not case.use_l2norm:
        k = k * (d_k**-0.5)
    use_indices = seq_len < 16 and (case.use_state or case.with_conv)
    slots = 4 if use_indices else batch
    st0 = (
        torch.randn(slots, h_v, d_k, d_v, device=device, dtype=torch.float32) * 0.1
        if case.use_state
        else None
    )
    cs0 = (
        torch.randn(slots, ring_size, c_dim, device=device, dtype=dtype) * 0.2
        if case.with_conv
        else None
    )
    (pk_act, pv_act, pg_act, pb_act), (pk_ref, pv_ref, pg_ref, pb_ref) = _make_pending_buffers(
        batch,
        pend_cap,
        case.dims,
        device=device,
        dtype=dtype,
        with_g=case.with_g,
        packed=case.packed_pending,
    )
    st_act = st0.clone() if st0 is not None else None
    st_ref = st0.clone() if st0 is not None else None
    cs_act = cs0.clone() if cs0 is not None else None
    cs_ref = cs0.clone() if cs0 is not None else None
    shared_kw: dict[str, object] = {
        "a_log": torch.randn(h_v, device=device, dtype=torch.float32) * 0.2
        if case.with_g
        else None,
        "dt_bias": torch.randn(h_v, device=device, dtype=torch.float32) * 0.1
        if case.with_g
        else None,
        "use_qk_l2norm": case.use_l2norm,
        "norm": (
            Norm.rms(
                torch.randn(d_v, device=device, dtype=dtype) * 0.2 + 1.0,
                eps=1e-6,
                gate=torch.randn(batch, seq_len, h_v, d_v, device=device, dtype=dtype) * 0.3,
            )
            if case.with_norm
            else None
        ),
        "state_indices": (
            torch.tensor([1, -1, 5], device=device, dtype=torch.int32) if use_indices else None
        ),
        "conv_weight": torch.randn(c_dim, 4, device=device, dtype=dtype) * 0.2
        if case.with_conv
        else None,
        "conv_bias": torch.randn(c_dim, device=device, dtype=dtype) * 0.05
        if case.with_conv
        else None,
        "conv_state_pos": (
            torch.tensor([ring_size + 2, 0, 5], device=device, dtype=torch.int32)
            if case.with_conv
            else None
        ),
        "pending_len": torch.tensor([0, 2, min(4, pend_cap)], device=device, dtype=torch.int32),
        "commit": False,
        "update_pending": True,
    }
    with torch.inference_mode():
        out_act, launched = _record_triton_launches(
            lambda: gated_delta_net(
                q,
                k,
                v,
                a_raw,
                b_raw,
                state=st_act,
                conv_state=cs_act,
                pending_key=pk_act,
                pending_value=pv_act,
                pending_g=pg_act,
                pending_beta=pb_act,
                **shared_kw,  # type: ignore[arg-type]
            )
        )
        out_ref = gated_delta_net_reference(
            q,
            k,
            v,
            a_raw,
            b_raw,
            state=st_ref,
            conv_state=cs_ref,
            pending_key=pk_ref,
            pending_value=pv_ref,
            pending_g=pg_ref,
            pending_beta=pb_ref,
            **shared_kw,  # type: ignore[arg-type]
        )

    target = AcceleratorTarget.from_device(q.device)
    if target.is_amd_hip and seq_len < 16 and d_v <= 128:
        assert launched == ["gdn_recurrent_kernel"], launched
    elif seq_len < 16 and case.with_conv:
        assert launched[0] == "gdn_recurrent_kernel", launched
        assert "causal_conv1d_step_kernel" not in launched, launched

    torch.testing.assert_close(out_act, out_ref, atol=tol, rtol=tol)
    if st_act is not None and st_ref is not None and st0 is not None:
        torch.testing.assert_close(st_act, st_ref, atol=tol, rtol=tol)
        if use_indices:
            torch.testing.assert_close(st_act[[0, 2, 3]], st0[[0, 2, 3]])
    if cs_act is not None and cs_ref is not None:
        assert torch.equal(cs_act, cs_ref)
    torch.testing.assert_close(pk_act, pk_ref, atol=tol, rtol=tol)
    torch.testing.assert_close(pv_act, pv_ref, atol=tol, rtol=tol)
    torch.testing.assert_close(pb_act, pb_ref, atol=tol, rtol=tol)
    if pg_act is not None and pg_ref is not None:
        torch.testing.assert_close(pg_act, pg_ref, atol=tol, rtol=tol)


def _assert_nvidia_split_v_verify_parity(
    target: AcceleratorTarget,
    dims: tuple[int, int, int, int],
    step_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    states: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    conv_pos: torch.Tensor,
    pending_len: torch.Tensor,
    layer_kw: dict[str, object],
    norm_weight: torch.Tensor,
) -> None:
    """Exercise split-V cooperative RMSNorm on NVIDIA CUDA via backend override."""
    qkv, a_t, b_t, z_t = step_inputs
    nv_arch = resolve_nvidia_tuning(target)
    assert nv_arch is not None
    nv_split_v = make_nvidia_backend(
        replace(
            nv_arch,
            gdn_recurrent=replace(
                nv_arch.gdn_recurrent,
                rules=tuple(
                    replace(rule, cfg=replace(rule.cfg, fuse_norm_split_v=True))
                    for rule in nv_arch.gdn_recurrent.rules
                ),
            ),
        )
    )
    h_k, h_v, d_k, d_v = dims
    st_nv, cs_nv, pkv_nv, pab_nv = (t.clone() for t in states)
    st_ref, cs_ref, pkv_ref, pab_ref = (t.clone() for t in states)
    pk_nv, pv_nv, pa_nv, pb_nv = _split_packed_pending(pkv_nv, pab_nv, h_k, h_v)
    pk_r, pv_r, pa_r, pb_r = _split_packed_pending(pkv_ref, pab_ref, h_k, h_v)
    q_v, k_v, v_v = _split_qkv_views(qkv, h_k, h_v, d_k, d_v)
    out_nv, launched_nv = _record_triton_launches(
        lambda: launch_gated_delta_net(
            q_v,
            k_v,
            v_v,
            a_t,
            b_t,
            a_log=layer_kw["a_log"],  # type: ignore[arg-type]
            dt_bias=layer_kw["dt_bias"],  # type: ignore[arg-type]
            scale=d_k**-0.5,
            use_qk_l2norm=True,
            l2norm_eps=1e-6,
            norm=Norm.rms(norm_weight, eps=1e-6, weight_offset=0.0, gate=z_t, gate_type="silu"),
            state=st_nv,
            state_indices=None,
            pending_key=pk_nv,
            pending_value=pv_nv,
            pending_g=pa_nv,
            pending_beta=pb_nv,
            pending_len=pending_len,
            commit=False,
            conv_weight=layer_kw["conv_weight"],  # type: ignore[arg-type]
            conv_bias=layer_kw["conv_bias"],  # type: ignore[arg-type]
            conv_state=cs_nv,
            conv_state_pos=conv_pos,
            update_pending=True,
            backend=nv_split_v,
        )
    )
    assert isinstance(out_nv, torch.Tensor)
    assert launched_nv == ["gdn_recurrent_kernel"], launched_nv
    out_ref = gated_delta_net_reference(
        q_v,
        k_v,
        v_v,
        a_t,
        b_t,
        norm=Norm.rms(norm_weight, eps=1e-6, gate=z_t),
        state=st_ref,
        conv_state=cs_ref,
        conv_state_pos=conv_pos,
        pending_key=pk_r,
        pending_value=pv_r,
        pending_g=pa_r,
        pending_beta=pb_r,
        pending_len=pending_len,
        commit=False,
        update_pending=True,
        **layer_kw,  # type: ignore[arg-type]
    )
    for act, ref in ((out_nv, out_ref), (st_nv, st_ref), (pkv_nv, pkv_ref), (pab_nv, pab_ref)):
        torch.testing.assert_close(act, ref, atol=2.5e-2, rtol=2.5e-2)
    assert torch.equal(cs_nv, cs_ref)


@pytest.mark.parametrize("device", _DEVICES)
def test_gdn_speculative_verify_multi_round_and_nvidia_split_v_norm(device: str) -> None:
    """Multi-round GPU speculative verify matches uninterrupted truth (+ NVIDIA split-V norm)."""
    batch, dims = 2, (8, 16, 128, 128)
    h_k, h_v, d_k, d_v = dims
    prefill_len, verify_len, total_len = 6, 6, 24
    (qkv_full, a_full, b_full, z_full), states, layer_kw, norm_w = _make_spec_verify_inputs(
        batch,
        total_len,
        dims,
        device=device,
        dtype=torch.bfloat16,
        pend_cap=verify_len,
        seed=4400,
        zero_state=True,
    )
    state, conv_ring, pending_kv, pending_ab = states

    with torch.inference_mode():
        out_truth = _uninterrupted_spec_truth(
            qkv_full, a_full, b_full, z_full, dims, layer_kw, norm_w
        )
        pk, pv, pa, pb = _split_packed_pending(pending_kv, pending_ab, h_k, h_v)
        q_pf, k_pf, v_pf = _split_qkv_views(qkv_full[:, :prefill_len], h_k, h_v, d_k, d_v)
        gated_delta_net(
            q_pf,
            k_pf,
            v_pf,
            a_full[:, :prefill_len],
            b_full[:, :prefill_len],
            norm=Norm.rms(norm_w, eps=1e-6, gate=z_full[:, :prefill_len]),
            state=state,
            conv_state=conv_ring,
            conv_state_pos=torch.zeros(batch, device=device, dtype=torch.int32),
            commit=True,
            **layer_kw,  # type: ignore[arg-type]
        )

        target = AcceleratorTarget.from_device(qkv_full.device)
        cursors = [prefill_len] * batch
        pending_len = torch.zeros(batch, device=device, dtype=torch.int32)
        conv_pos = torch.tensor(cursors, device=device, dtype=torch.int32)
        for round_acc in ([0, 3], [4, 2], [2, 5]):
            conv_pos = torch.tensor(cursors, device=device, dtype=torch.int32)
            qkv_step = torch.stack([qkv_full[b, c : c + verify_len] for b, c in enumerate(cursors)])
            a_step = torch.stack([a_full[b, c : c + verify_len] for b, c in enumerate(cursors)])
            b_step = torch.stack([b_full[b, c : c + verify_len] for b, c in enumerate(cursors)])
            z_step = torch.stack([z_full[b, c : c + verify_len] for b, c in enumerate(cursors)])
            q_s, k_s, v_s = _split_qkv_views(qkv_step, h_k, h_v, d_k, d_v)

            def _verify_step(
                qs: torch.Tensor = q_s,
                ks: torch.Tensor = k_s,
                vs: torch.Tensor = v_s,
                a_: torch.Tensor = a_step,
                b_: torch.Tensor = b_step,
                z_: torch.Tensor = z_step,
                cp: torch.Tensor = conv_pos,
                pl: torch.Tensor = pending_len,
            ) -> torch.Tensor:
                return gated_delta_net(
                    qs,
                    ks,
                    vs,
                    a_,
                    b_,
                    norm=Norm.rms(norm_w, eps=1e-6, gate=z_),
                    state=state,
                    conv_state=conv_ring,
                    conv_state_pos=cp,
                    pending_key=pk,
                    pending_value=pv,
                    pending_g=pa,
                    pending_beta=pb,
                    pending_len=pl,
                    commit=False,
                    update_pending=True,
                    **layer_kw,  # type: ignore[arg-type]
                )

            out_v, launched = _record_triton_launches(_verify_step)
            assert isinstance(out_v, torch.Tensor)
            if target.is_amd_hip:
                assert launched == ["gdn_recurrent_kernel"], launched
            for b, c in enumerate(cursors):
                torch.testing.assert_close(
                    out_v[b], out_truth[b, c : c + verify_len], atol=3e-2, rtol=3e-2
                )
                cursors[b] = c + round_acc[b]
            pending_len = torch.tensor(round_acc, device=device, dtype=torch.int32)

        if target.is_nvidia_cuda:
            _assert_nvidia_split_v_verify_parity(
                target,
                dims,
                (
                    qkv_full[:, :verify_len],
                    a_full[:, :verify_len],
                    b_full[:, :verify_len],
                    z_full[:, :verify_len],
                ),
                states,
                conv_pos,
                pending_len,
                layer_kw,
                norm_w,
            )


@pytest.mark.parametrize("device", _DEVICES)
def test_gdn_speculative_verify_graph_workspace_cudagraph(device: str) -> None:
    """Verify fused speculative verify in GraphWorkspace + CUDAGraph wraps 4-slot ring cleanly."""
    batch, dims, seq_len = 2, (8, 16, 128, 128), 6
    h_k, h_v, d_k, d_v = dims
    (static_qkv, static_a, static_b, static_z), states, layer_kw, norm_w = _make_spec_verify_inputs(
        batch,
        seq_len,
        dims,
        device=device,
        dtype=torch.bfloat16,
        pend_cap=seq_len,
        seed=4500,
    )
    static_state, static_conv, static_pkv, static_pab = states
    shared_kw: dict[str, object] = {**layer_kw, "commit": False, "update_pending": True}

    with torch.inference_mode():
        static_pos = torch.zeros(batch, device=device, dtype=torch.int32)
        static_plen = torch.zeros(batch, device=device, dtype=torch.int32)
        static_out = torch.empty(batch, seq_len, h_v, d_v, device=device, dtype=torch.bfloat16)

        def _body() -> torch.Tensor:
            q_v, k_v, v_v = _split_qkv_views(static_qkv, h_k, h_v, d_k, d_v)
            pk, pv, pa, pb = _split_packed_pending(static_pkv, static_pab, h_k, h_v)
            return gated_delta_net(
                q_v,
                k_v,
                v_v,
                static_a,
                static_b,
                norm=Norm.rms(norm_w, eps=1e-6, gate=static_z),
                state=static_state,
                conv_state=static_conv,
                conv_state_pos=static_pos,
                pending_key=pk,
                pending_value=pv,
                pending_g=pa,
                pending_beta=pb,
                pending_len=static_plen,
                **shared_kw,  # type: ignore[arg-type]
            )

        inits = tuple(t.clone() for t in states)
        _body()
        for dst, src in zip(states, inits, strict=True):
            dst.copy_(src)
        static_pos.zero_()
        static_plen.zero_()
        torch.cuda.synchronize()

        workspace = GraphWorkspace(device)
        graph = torch.cuda.CUDAGraph()
        with workspace, torch.cuda.graph(graph):
            captured_out, launched = _record_triton_launches(_body)
            assert isinstance(captured_out, torch.Tensor)
            static_out.copy_(captured_out)
        if AcceleratorTarget.from_device(static_qkv.device).is_amd_hip:
            assert launched == ["gdn_recurrent_kernel"], launched

        for dst, src in zip(states, inits, strict=True):
            dst.copy_(src)
        ref_state, ref_conv, ref_pkv, ref_pab = (src.clone() for src in inits)
        pos_cursor, prev_acc = [0, 3], [0, 0]

        # Replay 10 steps (wrapping the 4-slot GraphWorkspace counter ring 2.5x).
        for step in range(10):
            torch.manual_seed(4600 + step)
            for buf in (static_qkv, static_a, static_b, static_z):
                buf.copy_(torch.randn_like(buf) * 0.2)
            static_pos.copy_(torch.tensor(pos_cursor, device=device, dtype=torch.int32))
            static_plen.copy_(torch.tensor(prev_acc, device=device, dtype=torch.int32))
            graph.replay()
            torch.cuda.synchronize()

            q_v, k_v, v_v = _split_qkv_views(static_qkv, h_k, h_v, d_k, d_v)
            pk_r, pv_r, pa_r, pb_r = _split_packed_pending(ref_pkv, ref_pab, h_k, h_v)
            ref_out = gated_delta_net_reference(
                q_v,
                k_v,
                v_v,
                static_a,
                static_b,
                norm=Norm.rms(norm_w, eps=1e-6, gate=static_z),
                state=ref_state,
                conv_state=ref_conv,
                conv_state_pos=static_pos,
                pending_key=pk_r,
                pending_value=pv_r,
                pending_g=pa_r,
                pending_beta=pb_r,
                pending_len=static_plen,
                **shared_kw,  # type: ignore[arg-type]
            )
            for act, ref in (
                (static_out, ref_out),
                (static_state, ref_state),
                (static_pkv, ref_pkv),
                (static_pab, ref_pab),
            ):
                torch.testing.assert_close(act, ref, atol=2.5e-2, rtol=2.5e-2)
            assert torch.equal(static_conv, ref_conv)
            prev_acc = [step % (seq_len + 1), (step * 2 + 1) % (seq_len + 1)]
            pos_cursor = [pos_cursor[0] + prev_acc[0], pos_cursor[1] + prev_acc[1]]

        assert torch.equal(workspace._slab, torch.zeros_like(workspace._slab))


@pytest.mark.parametrize("device", _DEVICES)
def test_gdn_speculative_verify_opcheck_and_compile(device: str) -> None:
    """Verify ``opcheck`` and ``torch.compile(fullgraph=True, dynamic=True)`` for update_pending."""
    dims = (4, 8, 64, 64)
    h_k, h_v, d_k, d_v = dims
    (qkv_op, g_op, b_op, z_op), (st_op, cs_op, pkv_op, pab_op), layer_kw, norm_w = (
        _make_spec_verify_inputs(
            2, 4, dims, device=device, dtype=torch.bfloat16, pend_cap=6, seed=4700, zero_state=True
        )
    )
    q_op, k_op, v_op = _split_qkv_views(qkv_op, h_k, h_v, d_k, d_v)

    with torch.inference_mode():
        # 1. opcheck on mutated (state, conv_state, pending_*) with packed split views.
        pk_op, pv_op, pa_op, pb_op = _split_packed_pending(pkv_op, pab_op, h_k, h_v)
        torch.library.opcheck(
            torch.ops.piper_kernels.gated_delta_net.default,
            (
                q_op,
                k_op,
                v_op,
                g_op,
                b_op,
                None,
                True,
                1e-6,
                st_op.clone(),
                None,
                pk_op,
                pv_op,
                pa_op,
                pb_op,
                torch.tensor([0, 2], device=device, dtype=torch.int32),
                False,
                layer_kw["a_log"],
                layer_kw["dt_bias"],
                norm_w,
                1e-6,
                0.0,
                z_op,
                "silu",
                layer_kw["conv_weight"],
                layer_kw["conv_bias"],
                cs_op.clone(),
                torch.tensor([0, 3], device=device, dtype=torch.int32),
                1,
                "silu",
                True,
            ),
        )

        # 2. torch.compile(fullgraph=True, dynamic=True) with dynamic batch & seq_len.
        a_log_t = layer_kw["a_log"]
        dt_bias_t = layer_kw["dt_bias"]
        conv_w_t = layer_kw["conv_weight"]
        conv_b_t = layer_kw["conv_bias"]
        torch._dynamo.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled_fn = torch.compile(
            lambda q_, k_, v_, a_, b_, z_, st_, cs_, cp_, pkv_, pab_, pl_: gated_delta_net(
                q_,
                k_,
                v_,
                a_,
                b_,
                a_log=a_log_t,  # type: ignore[arg-type]
                dt_bias=dt_bias_t,  # type: ignore[arg-type]
                norm=Norm.rms(norm_w, eps=1e-6, gate=z_),
                state=st_,
                conv_weight=conv_w_t,  # type: ignore[arg-type]
                conv_bias=conv_b_t,  # type: ignore[arg-type]
                conv_state=cs_,
                conv_state_pos=cp_,
                pending_key=pkv_.split((h_k, h_v), dim=2)[0],
                pending_value=pkv_.split((h_k, h_v), dim=2)[1],
                pending_g=pab_.split((h_v, h_v), dim=2)[0],
                pending_beta=pab_.split((h_v, h_v), dim=2)[1],
                pending_len=pl_,
                commit=False,
                update_pending=True,
            ),
            backend=counter,
            fullgraph=True,
            dynamic=True,
        )
        for idx_dyn, (batch_dyn, seq_dyn) in enumerate(((2, 4), (3, 6), (1, 1))):
            (qkv_d, a_d, b_d, z_d), (st_d, cs_d, pkv_d, pab_d), _, _ = _make_spec_verify_inputs(
                batch_dyn,
                seq_dyn,
                dims,
                device=device,
                dtype=torch.bfloat16,
                pend_cap=8,
                seed=4710 + idx_dyn,
            )
            q_d, k_d, v_d = _split_qkv_views(qkv_d, h_k, h_v, d_k, d_v)
            cp_d = torch.zeros(batch_dyn, device=device, dtype=torch.int32)
            pl_d = torch.full((batch_dyn,), 2, device=device, dtype=torch.int32)
            st_r, cs_r, pkv_r, pab_r = st_d.clone(), cs_d.clone(), pkv_d.clone(), pab_d.clone()
            if idx_dyn < 2:
                for t_mark in (q_d, k_d, v_d, a_d, b_d, z_d, st_d, cs_d, cp_d, pkv_d, pab_d, pl_d):
                    torch._dynamo.mark_dynamic(t_mark, 0)
                for t_mark in (q_d, k_d, v_d, a_d, b_d, z_d):
                    torch._dynamo.mark_dynamic(t_mark, 1)
            out_c = compiled_fn(q_d, k_d, v_d, a_d, b_d, z_d, st_d, cs_d, cp_d, pkv_d, pab_d, pl_d)
            pk_r, pv_r, pa_r, pb_r = _split_packed_pending(pkv_r, pab_r, h_k, h_v)
            out_r = gated_delta_net_reference(
                q_d,
                k_d,
                v_d,
                a_d,
                b_d,
                norm=Norm.rms(norm_w, eps=1e-6, gate=z_d),
                state=st_r,
                conv_state=cs_r,
                conv_state_pos=cp_d,
                pending_key=pk_r,
                pending_value=pv_r,
                pending_g=pa_r,
                pending_beta=pb_r,
                pending_len=pl_d,
                commit=False,
                update_pending=True,
                **layer_kw,  # type: ignore[arg-type]
            )
            for act, ref in ((out_c, out_r), (st_d, st_r), (pkv_d, pkv_r), (pab_d, pab_r)):
                torch.testing.assert_close(act, ref, atol=2.5e-2, rtol=2.5e-2)
            assert torch.equal(cs_d, cs_r)
            if idx_dyn == 1:
                assert counter.frame_count == 1


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("gate_type", ["silu", "sigmoid"])
@pytest.mark.parametrize(
    ("seq_len", "d_v"),
    [
        pytest.param(1, 128, id="decode-d128"),
        pytest.param(4, 128, id="mtp-d128"),
        pytest.param(20, 128, id="chunked-d128"),
        pytest.param(4, 160, id="fallback-d160"),
    ],
)
def test_gated_delta_net_norm_before_gate_false_parity(
    device: str,
    gate_type: str,
    seq_len: int,
    d_v: int,
) -> None:
    """Verify Mamba2-style ``norm_before_gate=False`` across decode, MTP, chunked, and fallback."""
    batch, h_k, h_v, d_k = 2, 2, 4, 64
    q, k, v, _, _ = _make_inputs(
        batch,
        seq_len,
        h_k,
        h_v,
        d_k,
        d_v,
        device=device,
        dtype=torch.bfloat16,
        seed=4900 + seq_len + d_v + int(gate_type == "sigmoid"),
    )
    gen = torch.Generator(device="cpu").manual_seed(4910 + seq_len + d_v)
    a = torch.randn((batch, seq_len, h_v), generator=gen).to(device=device, dtype=torch.bfloat16)
    b = torch.randn((batch, seq_len, h_v), generator=gen).to(device=device, dtype=torch.bfloat16)
    a_log = (torch.randn((h_v,), generator=gen) * 0.25).to(device=device, dtype=torch.float32)
    dt_bias = (torch.randn((h_v,), generator=gen) * 0.25).to(device=device, dtype=torch.float32)
    nw = (torch.randn((h_v, d_v), generator=gen) * 0.2).to(device=device, dtype=torch.bfloat16)
    ng = (torch.randn((batch, seq_len, h_v, d_v), generator=gen) * 1.5).to(
        device=device, dtype=torch.bfloat16
    )
    gt = "silu" if gate_type == "silu" else "sigmoid"
    norm_false = Norm.rms(
        nw, eps=1e-5, weight_offset=1.0, gate=ng, gate_type=gt, norm_before_gate=False
    )
    norm_true = Norm.rms(
        nw, eps=1e-5, weight_offset=1.0, gate=ng, gate_type=gt, norm_before_gate=True
    )

    st_init = (torch.randn((batch, h_v, d_k, d_v), generator=gen) * 0.2).to(
        device=device, dtype=torch.float32
    )
    st_act = st_init.clone()
    st_ref = st_init.clone()
    with torch.inference_mode():
        actual = gated_delta_net(
            q, k, v, a, b, a_log=a_log, dt_bias=dt_bias, norm=norm_false, state=st_act, commit=True
        )
        expected = gated_delta_net_reference(
            q, k, v, a, b, a_log=a_log, dt_bias=dt_bias, norm=norm_false, state=st_ref, commit=True
        )
        norm_first = gated_delta_net_reference(
            q,
            k,
            v,
            a,
            b,
            a_log=a_log,
            dt_bias=dt_bias,
            norm=norm_true,
            state=st_init.clone(),
            commit=True,
        )
    out_tol = (5e-2, 8e-2) if seq_len >= 16 else (3e-2, 3e-2)
    torch.testing.assert_close(actual, expected, rtol=out_tol[0], atol=out_tol[1])
    torch.testing.assert_close(st_act, st_ref, rtol=3e-2, atol=3e-2)
    assert (actual.float() - norm_first.float()).abs().max().item() > 0.1


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_net_norm_before_gate_false_split_v_opcheck_compile_graph(
    device: str,
) -> None:
    """Verify split-V epilogue, opcheck, dynamic compile, and CUDAGraph for gate-first norm."""
    torch.manual_seed(4950)
    batch, h_k, h_v, d_k, d_v = 2, 2, 4, 64, 128
    q, k, v, g, beta = _make_inputs(
        batch, 4, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, seed=4950
    )
    assert g is not None
    nw = torch.randn((d_v,), device=device, dtype=torch.bfloat16) * 0.2
    ng = torch.randn((batch, 4, h_v, d_v), device=device, dtype=torch.bfloat16) * 1.5
    st0 = torch.randn((batch, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.1

    with torch.inference_mode():
        # 1. NVIDIA split-V cooperative epilogue with norm_before_gate=False.
        target = AcceleratorTarget.from_device(q.device)
        if target.is_nvidia_cuda:
            nv_arch = resolve_nvidia_tuning(target)
            assert nv_arch is not None
            nv_split_v = make_nvidia_backend(
                replace(
                    nv_arch,
                    gdn_recurrent=replace(
                        nv_arch.gdn_recurrent,
                        rules=tuple(
                            replace(rule, cfg=replace(rule.cfg, fuse_norm_split_v=True))
                            for rule in nv_arch.gdn_recurrent.rules
                        ),
                    ),
                )
            )
            st_sv = st0.clone()
            st_sv_ref = st0.clone()
            out_sv, launched_sv = _record_triton_launches(
                lambda: launch_gated_delta_net(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    scale=d_k**-0.5,
                    use_qk_l2norm=True,
                    l2norm_eps=1e-6,
                    norm=Norm.rms(
                        nw,
                        eps=1e-5,
                        weight_offset=1.0,
                        gate=ng,
                        gate_type="silu",
                        norm_before_gate=False,
                    ),
                    state=st_sv,
                    state_indices=None,
                    pending_key=None,
                    pending_value=None,
                    pending_g=None,
                    pending_beta=None,
                    pending_len=None,
                    commit=True,
                    backend=nv_split_v,
                )
            )
            assert isinstance(out_sv, torch.Tensor)
            assert launched_sv == ["gdn_recurrent_kernel"], launched_sv
            ref_sv = gated_delta_net_reference(
                q,
                k,
                v,
                g,
                beta,
                norm=Norm.rms(
                    nw,
                    eps=1e-5,
                    weight_offset=1.0,
                    gate=ng,
                    gate_type="silu",
                    norm_before_gate=False,
                ),
                state=st_sv_ref,
                commit=True,
            )
            torch.testing.assert_close(out_sv, ref_sv, rtol=3e-2, atol=3e-2)
            torch.testing.assert_close(st_sv, st_sv_ref, rtol=3e-2, atol=3e-2)

        # 2. torch.library.opcheck with norm_before_gate=False.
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
                st0.clone(),
                None,
                None,
                None,
                None,
                None,
                None,
                True,
                None,
                None,
                nw,
                1e-5,
                1.0,
                ng,
                "silu",
                None,
                None,
                None,
                None,
                1,
                "silu",
                False,
                False,
            ),
            test_utils=("test_schema", "test_faketensor"),
        )

        # 3. torch.compile(fullgraph=True, dynamic=True) across recurrent + chunked (1 frame).
        torch.compiler.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(
            lambda q_, k_, v_, g_, b_, ng_, st_: gated_delta_net(
                q_,
                k_,
                v_,
                g_,
                b_,
                norm=Norm.rms(
                    nw, weight_offset=1.0, gate=ng_, gate_type="silu", norm_before_gate=False
                ),
                state=st_,
                commit=True,
            ),
            backend=counter,
            fullgraph=True,
            dynamic=True,
        )
        for dyn_b, dyn_t in ((3, 5), (5, 20)):
            qd, kd, vd, gd, bd = _make_inputs(
                dyn_b,
                dyn_t,
                h_k,
                h_v,
                d_k,
                d_v,
                device=device,
                dtype=torch.bfloat16,
                seed=4960 + dyn_t,
            )
            assert gd is not None
            ngd = torch.randn((dyn_b, dyn_t, h_v, d_v), device=device, dtype=torch.bfloat16) * 1.5
            st_c = torch.zeros((dyn_b, h_v, d_k, d_v), device=device, dtype=torch.float32)
            st_r = st_c.clone()
            out_c = compiled(qd, kd, vd, gd, bd, ngd, st_c)
            out_r = gated_delta_net_reference(
                qd,
                kd,
                vd,
                gd,
                bd,
                norm=Norm.rms(
                    nw, weight_offset=1.0, gate=ngd, gate_type="silu", norm_before_gate=False
                ),
                state=st_r,
                commit=True,
            )
            torch.testing.assert_close(out_c, out_r, rtol=5e-2, atol=8e-2)
            torch.testing.assert_close(st_c, st_r, rtol=3e-2, atol=3e-2)
        assert counter.frame_count == 1

        # 4. CUDA Graph capture & replay with norm_before_gate=False.
        st_cg = st0.clone()
        _ = gated_delta_net(
            q,
            k,
            v,
            g,
            beta,
            norm=Norm.rms(
                nw, weight_offset=1.0, gate=ng, gate_type="sigmoid", norm_before_gate=False
            ),
            state=st_cg.clone(),
            commit=True,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = gated_delta_net(
                q,
                k,
                v,
                g,
                beta,
                norm=Norm.rms(
                    nw, weight_offset=1.0, gate=ng, gate_type="sigmoid", norm_before_gate=False
                ),
                state=st_cg,
                commit=True,
            )
        st_cg.copy_(st0)
        graph.replay()
        torch.cuda.synchronize()
        st_cg_ref = st0.clone()
        cg_ref = gated_delta_net_reference(
            q,
            k,
            v,
            g,
            beta,
            norm=Norm.rms(
                nw, weight_offset=1.0, gate=ng, gate_type="sigmoid", norm_before_gate=False
            ),
            state=st_cg_ref,
            commit=True,
        )
        torch.testing.assert_close(cg_out, cg_ref, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(st_cg, st_cg_ref, rtol=3e-2, atol=3e-2)


def _make_gdp_inputs(  # noqa: PLR0913 - test input fixture mirrors full GDP tensor geometry
    batch: int,
    seq_len: int,
    h_k: int,
    h_v: int,
    n_h: int,
    d_k: int,
    d_v: int,
    *,
    device: str,
    dtype: torch.dtype,
    with_g: bool = True,
    seed: int = 5101,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn((batch, seq_len, h_k, d_k), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    k = torch.randn((batch, seq_len, h_k, n_h, d_k), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    v = torch.randn((batch, seq_len, h_v, n_h, d_v), generator=gen, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    g = (
        (
            -torch.nn.functional.softplus(torch.randn((batch, seq_len, h_v), generator=gen)) * 0.25
        ).to(device=device, dtype=torch.float32)
        if with_g
        else None
    )
    beta = torch.sigmoid(torch.randn((batch, seq_len, h_v, n_h), generator=gen)).to(
        device=device, dtype=torch.float32
    )
    return q, k, v, g, beta


def test_gated_delta_product_validation_and_meta() -> None:
    """Validate 5-D multi-step contracts, asymmetric conv channels, and meta tracing."""
    b, t, h_k, h_v, n_h, d_k, d_v = 2, 4, 2, 4, 3, 16, 8
    q = torch.empty((b, t, h_k, d_k), device="meta", dtype=torch.bfloat16)
    k5 = torch.empty((b, t, h_k, n_h, d_k), device="meta", dtype=torch.bfloat16)
    v5 = torch.empty((b, t, h_v, n_h, d_v), device="meta", dtype=torch.bfloat16)
    g3 = torch.empty((b, t, h_v), device="meta", dtype=torch.float32)
    beta4 = torch.empty((b, t, h_v, n_h), device="meta", dtype=torch.float32)
    nw = torch.empty((h_v, d_v), device="meta", dtype=torch.bfloat16)
    ng = torch.empty((b, t, h_v, d_v), device="meta", dtype=torch.bfloat16)
    conv_ch = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
    cw = torch.empty((conv_ch, 4), device="meta", dtype=torch.bfloat16)
    cs = torch.empty((b, 8, conv_ch), device="meta", dtype=torch.bfloat16)
    cpos = torch.empty((b,), device="meta", dtype=torch.int32)
    pk5 = torch.empty((b, 4, h_k, n_h, d_k), device="meta", dtype=torch.bfloat16)
    pv5 = torch.empty((b, 4, h_v, n_h, d_v), device="meta", dtype=torch.bfloat16)
    pg3 = torch.empty((b, 4, h_v), device="meta", dtype=torch.float32)
    pb4 = torch.empty((b, 4, h_v, n_h), device="meta", dtype=torch.float32)
    plen = torch.empty((b,), device="meta", dtype=torch.int32)

    out_meta = gated_delta_net(
        q,
        k5,
        v5,
        g3,
        beta4,
        decay_lower_bound=-4.0,
        norm=Norm.rms(nw, gate=ng, norm_before_gate=False),
        pending_key=pk5,
        pending_value=pv5,
        pending_g=pg3,
        pending_beta=pb4,
        pending_len=plen,
        commit=False,
        update_pending=True,
        conv_weight=cw,
        conv_state=cs,
        conv_state_pos=cpos,
    )
    assert out_meta.shape == (b, t, h_v, d_v)
    assert out_meta.device.type == "meta"

    # Mixed 4-D / 5-D rank mismatches and n_h mismatches must fail.
    k4 = torch.empty((b, t, h_k, d_k), device="meta", dtype=torch.bfloat16)
    v4 = torch.empty((b, t, h_v, d_v), device="meta", dtype=torch.bfloat16)
    beta3 = torch.empty((b, t, h_v), device="meta", dtype=torch.float32)
    with pytest.raises(ValueError, match="value must have shape"):
        gated_delta_net(q, k5, v4, g3, beta4)
    with pytest.raises(ValueError, match="beta must have shape"):
        gated_delta_net(q, k5, v5, g3, beta3)
    with pytest.raises(ValueError, match="value must have shape"):
        gated_delta_net(q, k4, v5, g3, beta3)
    with pytest.raises(ValueError, match="beta must have shape"):
        gated_delta_net(q, k4, v4, g3, beta4)
    with pytest.raises(ValueError, match="key n_h must be >= 1"):
        gated_delta_net(
            q,
            torch.empty((b, t, h_k, 0, d_k), device="meta", dtype=torch.bfloat16),
            torch.empty((b, t, h_v, 0, d_v), device="meta", dtype=torch.bfloat16),
            g3,
            torch.empty((b, t, h_v, 0), device="meta", dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="value must have shape"):
        gated_delta_net(
            q,
            k5,
            torch.empty((b, t, h_v, 2, d_v), device="meta", dtype=torch.bfloat16),
            g3,
            beta4,
        )
    with pytest.raises(ValueError, match="pending_key"):
        gated_delta_net(
            q,
            k5,
            v5,
            g3,
            beta4,
            pending_key=torch.empty((b, 4, h_k, d_k), device="meta", dtype=torch.bfloat16),
            pending_value=pv5,
            pending_g=pg3,
            pending_beta=pb4,
            pending_len=plen,
        )
    with pytest.raises(ValueError, match="pending_beta"):
        gated_delta_net(
            q,
            k5,
            v5,
            g3,
            beta4,
            pending_key=pk5,
            pending_value=pv5,
            pending_g=pg3,
            pending_beta=torch.empty((b, 4, h_v), device="meta", dtype=torch.float32),
            pending_len=plen,
        )
    with pytest.raises(ValueError, match="weight channels"):
        gated_delta_net(
            q,
            k5,
            v5,
            g3,
            beta4,
            conv_weight=torch.empty(
                (2 * h_k * d_k + h_v * d_v, 4), device="meta", dtype=torch.bfloat16
            ),
        )


def test_gated_delta_product_decay_lower_bound_validation_and_cpu_rejection() -> None:
    """Validate decay_lower_bound bounds/types and CPU rejection before state mutation."""
    b, t, h_k, h_v, n_h, d_k, d_v = 2, 4, 2, 4, 3, 16, 8
    q = torch.empty((b, t, h_k, d_k), device="meta", dtype=torch.bfloat16)
    k5 = torch.empty((b, t, h_k, n_h, d_k), device="meta", dtype=torch.bfloat16)
    v5 = torch.empty((b, t, h_v, n_h, d_v), device="meta", dtype=torch.bfloat16)
    g3 = torch.empty((b, t, h_v), device="meta", dtype=torch.float32)
    beta4 = torch.empty((b, t, h_v, n_h), device="meta", dtype=torch.float32)

    with pytest.raises(ValueError, match="decay_lower_bound requires g"):
        gated_delta_net(q, k5, v5, None, beta4, decay_lower_bound=-4.0)
    with pytest.raises(ValueError, match="decay_lower_bound must be <= 0"):
        gated_delta_net(q, k5, v5, g3, beta4, decay_lower_bound=0.5)
    with pytest.raises(ValueError, match="finite float"):
        gated_delta_net(q, k5, v5, g3, beta4, decay_lower_bound=float("-inf"))
    with pytest.raises(TypeError, match="decay_lower_bound"):
        gated_delta_net(q, k5, v5, g3, beta4, decay_lower_bound=True)  # type: ignore[arg-type]

    ma = torch.empty((b, t, h_v), device="meta", dtype=torch.bfloat16)
    mb = torch.empty((b, t, h_v), device="meta", dtype=torch.bfloat16)
    mal = torch.empty((h_v,), device="meta", dtype=torch.float32)
    mg, mbeta = softplus_decay_gates(ma, mb, mal, decay_lower_bound=-5.0)
    assert mg.shape == ma.shape
    assert mbeta.shape == mb.shape
    with pytest.raises(ValueError, match="decay_lower_bound must be <= 0"):
        softplus_decay_gates(ma, mb, mal, decay_lower_bound=1.0)
    with pytest.raises(ValueError, match="finite float"):
        softplus_decay_gates(ma, mb, mal, decay_lower_bound=float("nan"))

    # CPU rejection before mutating state.
    st_cpu = torch.zeros((b, h_v, d_k, d_v), dtype=torch.float32)
    with pytest.raises(ValueError, match="CUDA or ROCm GPU"):
        gated_delta_net(
            torch.randn(b, t, h_k, d_k, dtype=torch.bfloat16),
            torch.randn(b, t, h_k, n_h, d_k, dtype=torch.bfloat16),
            torch.randn(b, t, h_v, n_h, d_v, dtype=torch.bfloat16),
            -torch.rand(b, t, h_v),
            torch.rand(b, t, h_v, n_h),
            state=st_cpu,
            commit=True,
        )
    assert torch.equal(st_cpu, torch.zeros_like(st_cpu))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("dtype", "h_k", "h_v", "n_h", "d_k", "d_v", "with_g", "use_l2norm", "seq_len"),
    [
        pytest.param(torch.bfloat16, 4, 4, 3, 128, 64, True, True, 1, id="bf16-m5-t1"),
        pytest.param(torch.float16, 4, 4, 3, 128, 64, True, True, 22, id="fp16-m5-t22"),
        pytest.param(torch.float32, 4, 4, 3, 128, 64, True, True, 65, id="fp32-m5-t65"),
        pytest.param(torch.bfloat16, 2, 6, 3, 64, 96, True, True, 4, id="bf16-gqa3-t4"),
        pytest.param(torch.float16, 2, 6, 3, 64, 96, True, True, 16, id="fp16-gqa3-t16"),
        pytest.param(torch.float32, 2, 4, 2, 96, 80, True, True, 1, id="fp32-nh2-t1"),
        pytest.param(torch.bfloat16, 2, 4, 2, 96, 80, True, True, 22, id="bf16-nh2-t22"),
        pytest.param(torch.float16, 2, 4, 5, 64, 64, True, True, 4, id="fp16-nh5-t4"),
        pytest.param(torch.float32, 2, 4, 5, 64, 64, True, True, 65, id="fp32-nh5-t65"),
        pytest.param(torch.bfloat16, 2, 4, 3, 64, 64, False, True, 4, id="bf16-nog-t4"),
        pytest.param(torch.float32, 2, 4, 3, 64, 64, False, True, 16, id="fp32-nog-t16"),
        pytest.param(torch.float16, 2, 2, 3, 64, 64, True, False, 22, id="fp16-nol2-t22"),
        pytest.param(torch.bfloat16, 2, 2, 3, 160, 64, True, True, 4, id="bf16-dk160-t4"),
        pytest.param(torch.float32, 2, 2, 3, 160, 64, True, True, 22, id="fp32-dk160-t22"),
    ],
)
def test_gated_delta_product_matches_reference(
    device: str,
    dtype: torch.dtype,
    h_k: int,
    h_v: int,
    n_h: int,
    d_k: int,
    d_v: int,
    with_g: bool,
    use_l2norm: bool,
    seq_len: int,
) -> None:
    """Verify multi-step Gated DeltaProduct parity across decode, boundary, and chunked WY."""
    batch = 2
    q, k, v, g, beta = _make_gdp_inputs(
        batch,
        seq_len,
        h_k,
        h_v,
        n_h,
        d_k,
        d_v,
        device=device,
        dtype=dtype,
        with_g=with_g,
        seed=5200 + seq_len + n_h * 17 + d_k + d_v,
    )
    if not use_l2norm:
        k = k * (d_k**-0.5)
    st0 = torch.randn((batch, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.1
    st_act = st0.clone()
    st_ref = st0.clone()

    with torch.inference_mode():
        actual, launched = _record_triton_launches(
            lambda: gated_delta_net(
                q,
                k,
                v,
                g,
                beta,
                use_qk_l2norm=use_l2norm,
                state=st_act,
                commit=True,
            )
        )
        expected = gated_delta_net_reference(
            q,
            k,
            v,
            g,
            beta,
            use_qk_l2norm=use_l2norm,
            state=st_ref,
            commit=True,
        )

    assert isinstance(actual, torch.Tensor)
    if seq_len < GDN_CHUNK_MIN_SEQ_LEN or d_k > 128:
        assert launched == ["gdn_recurrent_kernel"], launched
    else:
        assert launched == [
            "gdn_prepare_qk_kernel",
            "gdn_chunk_kkt_cumsum_kernel",
            "gdn_chunk_solve_tril_kernel",
            "gdn_chunk_wy_kernel",
            "gdn_chunk_state_scan_kernel",
            "gdn_chunk_output_kernel",
        ], launched

    rtol, atol = _gdn_tol(dtype)
    if seq_len >= GDN_CHUNK_MIN_SEQ_LEN and dtype is torch.bfloat16:
        rtol, atol = 5e-2, 6e-2
    elif seq_len >= GDN_CHUNK_MIN_SEQ_LEN and dtype is torch.float16:
        rtol, atol = 2e-2, 2e-2
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(st_act, st_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_product_nh1_5d_and_step_major_strided_views(device: str) -> None:
    """5-D n_h=1 matches 4-D bit-for-bit, and transposed step-major views work zero-copy."""
    batch, h_k, h_v, d_k, d_v = 2, 2, 4, 64, 64
    for seq_len in (4, 22):
        q, k4, v4, g, beta3 = _make_inputs(
            batch,
            seq_len,
            h_k,
            h_v,
            d_k,
            d_v,
            device=device,
            dtype=torch.bfloat16,
            seed=5300 + seq_len,
        )
        st0 = torch.randn((batch, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.1
        st_4d = st0.clone()
        st_5d = st0.clone()
        with torch.inference_mode():
            out_4d = gated_delta_net(q, k4, v4, g, beta3, state=st_4d, commit=True)

            def _run_5d(
                q_: torch.Tensor = q,
                k_: torch.Tensor = k4,
                v_: torch.Tensor = v4,
                g_: torch.Tensor = g,
                b_: torch.Tensor = beta3,
                st_: torch.Tensor = st_5d,
            ) -> torch.Tensor:
                return gated_delta_net(
                    q_,
                    k_.unsqueeze(3),
                    v_.unsqueeze(3),
                    g_,
                    b_.unsqueeze(3),
                    state=st_,
                    commit=True,
                )

            out_5d, launched_5d = _record_triton_launches(_run_5d)
        assert isinstance(out_5d, torch.Tensor)
        if seq_len < 16:
            assert launched_5d == ["gdn_recurrent_kernel"], launched_5d
        assert torch.equal(out_4d, out_5d)
        assert torch.equal(st_4d, st_5d)

        # Step-major [B, T, n_h, H, D] passed zero-copy via .transpose(2, 3), both without and
        # with asymmetric conv1d (exercises fused recurrent strided loads and chunked _pack_qkv).
        n_h = 3
        k_sm = torch.randn((batch, seq_len, n_h, h_k, d_k), device=device, dtype=torch.bfloat16)
        v_sm = torch.randn((batch, seq_len, n_h, h_v, d_v), device=device, dtype=torch.bfloat16)
        b_sm = torch.sigmoid(
            torch.randn((batch, seq_len, n_h, h_v), device=device, dtype=torch.float32)
        )
        k_view = k_sm.transpose(2, 3)
        v_view = v_sm.transpose(2, 3)
        b_view = b_sm.transpose(2, 3)
        assert not k_view.is_contiguous()
        assert not v_view.is_contiguous()
        assert not b_view.is_contiguous()
        st_act = st0.clone()
        st_ref = st0.clone()
        with torch.inference_mode():
            out_act = gated_delta_net(q, k_view, v_view, g, b_view, state=st_act, commit=True)
            out_ref = gated_delta_net_reference(
                q, k_view, v_view, g, b_view, state=st_ref, commit=True
            )
        torch.testing.assert_close(out_act, out_ref, rtol=5e-2, atol=6e-2)
        torch.testing.assert_close(st_act, st_ref, rtol=5e-2, atol=6e-2)

        conv_ch = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
        cw = torch.randn((conv_ch, 4), device=device, dtype=torch.bfloat16) * 0.2
        cb = torch.randn((conv_ch,), device=device, dtype=torch.bfloat16) * 0.05
        cs_act = torch.randn((batch, 8, conv_ch), device=device, dtype=torch.bfloat16) * 0.2
        cs_ref = cs_act.clone()
        cpos = torch.tensor([1, 5], device=device, dtype=torch.int32)
        st_c_act = st0.clone()
        st_c_ref = st0.clone()
        with torch.inference_mode():
            out_c_act = gated_delta_net(
                q,
                k_view,
                v_view,
                g,
                b_view,
                state=st_c_act,
                conv_weight=cw,
                conv_bias=cb,
                conv_state=cs_act,
                conv_state_pos=cpos,
                commit=True,
            )
            out_c_ref = gated_delta_net_reference(
                q,
                k_view,
                v_view,
                g,
                b_view,
                state=st_c_ref,
                conv_weight=cw,
                conv_bias=cb,
                conv_state=cs_ref,
                conv_state_pos=cpos,
                commit=True,
            )
        torch.testing.assert_close(out_c_act, out_c_ref, rtol=5e-2, atol=6e-2)
        torch.testing.assert_close(st_c_act, st_c_ref, rtol=5e-2, atol=6e-2)
        torch.testing.assert_close(cs_act, cs_ref, rtol=0.0, atol=0.0)


def _assert_softplus_decay_lower_bound_parity(
    a_raw: torch.Tensor,
    b_raw: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    device: str,
) -> None:
    """Verify standalone softplus_decay_gates with decay_lower_bound (eager, compiled, grad)."""
    lb = -1.5
    g_sg, b_sg = softplus_decay_gates(a_raw, b_raw, a_log, dt_bias, decay_lower_bound=lb)
    g_sg_ref, b_sg_ref = softplus_decay_gates_reference(
        a_raw, b_raw, a_log, dt_bias, decay_lower_bound=lb
    )
    torch.testing.assert_close(g_sg, g_sg_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(b_sg, b_sg_ref, rtol=1e-5, atol=1e-5)
    assert float(g_sg.min().item()) >= lb - 1e-6

    torch.compiler.reset()
    sg_counter = CompileCounterWithBackend("inductor")
    compiled_sg = torch.compile(
        lambda a_, b_: softplus_decay_gates(a_, b_, a_log, dt_bias, decay_lower_bound=-1.5),
        backend=sg_counter,
        fullgraph=True,
        dynamic=True,
    )
    batch, _, h_v = a_raw.shape
    with torch.inference_mode():
        for dyn_t in (3, 7):
            a_dyn = torch.full((batch, dyn_t, h_v), 8.0, device=device, dtype=torch.bfloat16)
            b_dyn = torch.randn((batch, dyn_t, h_v), device=device, dtype=torch.bfloat16)
            g_c, b_c = compiled_sg(a_dyn, b_dyn)
            g_r, b_r = softplus_decay_gates_reference(
                a_dyn, b_dyn, a_log, dt_bias, decay_lower_bound=lb
            )
            torch.testing.assert_close(g_c, g_r, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(b_c, b_r, rtol=1e-5, atol=1e-5)
    assert sg_counter.frame_count == 1

    a_ag = a_raw.detach().float().requires_grad_(True)
    b_ag = b_raw.detach().float().requires_grad_(True)
    g_ag, beta_ag = softplus_decay_gates(a_ag, b_ag, a_log, dt_bias, decay_lower_bound=lb)
    (g_ag.sum() + beta_ag.sum()).backward()
    assert a_ag.grad is not None
    assert b_ag.grad is not None


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("n_h", "seq_len"),
    [
        (1, 1),
        (1, 65),
        (3, 4),
        (3, 22),
        (3, 65),
    ],
)
def test_gated_delta_net_decay_lower_bound_parity(device: str, n_h: int, seq_len: int) -> None:
    """Verify decay_lower_bound clamps log-decay on fused, precomputed, and standalone gates."""
    torch.manual_seed(5400 + n_h + seq_len)
    batch, h_k, h_v, d_k, d_v = 2, 2, 4, 128, 64
    q, k, v, _, beta = _make_gdp_inputs(
        batch,
        seq_len,
        h_k,
        h_v,
        n_h,
        d_k,
        d_v,
        device=device,
        dtype=torch.bfloat16,
        seed=5400 + n_h + seq_len,
    )
    if n_h == 1:
        k = k.squeeze(3)
        v = v.squeeze(3)
        beta = beta.squeeze(3)
    # Use large positive raw `a` so unclamped log-decay drops well below lower_bound = -1.5.
    a_raw = torch.full((batch, seq_len, h_v), 8.0, device=device, dtype=torch.bfloat16)
    b_raw = torch.randn(beta.shape, device=device, dtype=torch.bfloat16)
    a_log = torch.full((h_v,), 0.5, device=device, dtype=torch.float32)
    dt_bias = torch.full((h_v,), 0.25, device=device, dtype=torch.float32)
    lb = -1.5

    st0 = torch.randn((batch, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.2
    st_act = st0.clone()
    st_ref = st0.clone()
    st_unclamped = st0.clone()
    with torch.inference_mode():
        actual = gated_delta_net(
            q,
            k,
            v,
            a_raw,
            b_raw,
            a_log=a_log,
            dt_bias=dt_bias,
            decay_lower_bound=lb,
            state=st_act,
            commit=True,
        )
        expected = gated_delta_net_reference(
            q,
            k,
            v,
            a_raw,
            b_raw,
            a_log=a_log,
            dt_bias=dt_bias,
            decay_lower_bound=lb,
            state=st_ref,
            commit=True,
        )
        unclamped = gated_delta_net_reference(
            q,
            k,
            v,
            a_raw,
            b_raw,
            a_log=a_log,
            dt_bias=dt_bias,
            state=st_unclamped,
            commit=True,
        )
        # Precomputed g path with decay_lower_bound.
        g_pre = torch.full((batch, seq_len, h_v), -8.0, device=device, dtype=torch.float32)
        st_pre_act = st0.clone()
        st_pre_ref = st0.clone()
        out_pre_act = gated_delta_net(
            q, k, v, g_pre, beta, decay_lower_bound=lb, state=st_pre_act, commit=True
        )
        out_pre_ref = gated_delta_net_reference(
            q, k, v, g_pre, beta, decay_lower_bound=lb, state=st_pre_ref, commit=True
        )

    torch.testing.assert_close(actual, expected, rtol=5e-2, atol=6e-2)
    torch.testing.assert_close(st_act, st_ref, rtol=5e-2, atol=6e-2)
    assert (actual - unclamped).abs().max().item() > 1e-2
    assert (st_act - st_unclamped).abs().max().item() > 1e-2
    torch.testing.assert_close(out_pre_act, out_pre_ref, rtol=5e-2, atol=6e-2)
    torch.testing.assert_close(st_pre_act, st_pre_ref, rtol=5e-2, atol=6e-2)

    # Standalone softplus_decay_gates with decay_lower_bound (eager + compiled + autograd).
    if n_h == 1 and seq_len == 4:
        _assert_softplus_decay_lower_bound_parity(a_raw, b_raw, a_log, dt_bias, device=device)


@dataclass
class _Mistral5GdpFixture:
    batch: int
    h_k: int
    h_v: int
    n_h: int
    d_k: int
    d_v: int
    conv_ch: int
    ring_size: int
    state_indices: torch.Tensor
    conv_w: torch.Tensor
    conv_b: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    o_norm_w: torch.Tensor
    st_act: torch.Tensor
    st_ref: torch.Tensor
    cs_act: torch.Tensor
    cs_ref: torch.Tensor

    def slice_step(
        self, seq_len: int, seed_off: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Norm]:
        device = self.conv_w.device
        q_dim = self.h_k * self.d_k
        k_dim = self.h_k * self.n_h * self.d_k
        g_loc = torch.Generator(device="cpu").manual_seed(5600 + seed_off)
        qkv = (torch.randn((self.batch, seq_len, self.conv_ch), generator=g_loc) * 0.5).to(
            device=device, dtype=torch.bfloat16
        )
        q = qkv[:, :, :q_dim].view(self.batch, seq_len, self.h_k, self.d_k)
        k = qkv[:, :, q_dim : q_dim + k_dim].view(self.batch, seq_len, self.h_k, self.n_h, self.d_k)
        v = qkv[:, :, q_dim + k_dim :].view(self.batch, seq_len, self.h_v, self.n_h, self.d_v)
        a = torch.randn((self.batch, seq_len, self.h_v), device=device, dtype=torch.bfloat16) * 0.5
        b = (
            torch.randn(
                (self.batch, seq_len, self.h_v, self.n_h), device=device, dtype=torch.bfloat16
            )
            * 0.5
        )
        z = (
            torch.randn(
                (self.batch, seq_len, self.h_v, self.d_v), device=device, dtype=torch.bfloat16
            )
            * 0.5
        )
        norm = Norm.rms(self.o_norm_w, eps=1e-5, gate=z, gate_type="silu", norm_before_gate=False)
        return q, k, v, a, b, norm


def _make_mistral5_gdp_fixture(
    device: str, ring_size: int, kernel_size: int
) -> _Mistral5GdpFixture:
    batch, h_k, h_v, n_h, d_k, d_v = 3, 24, 24, 3, 128, 64
    num_slots = 5
    conv_ch = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
    gen = torch.Generator(device="cpu").manual_seed(5500 + ring_size * 10 + kernel_size)
    st0 = torch.zeros((num_slots, h_v, d_k, d_v), device=device, dtype=torch.float32)
    cs0 = torch.zeros((num_slots, ring_size, conv_ch), device=device, dtype=torch.bfloat16)
    return _Mistral5GdpFixture(
        batch=batch,
        h_k=h_k,
        h_v=h_v,
        n_h=n_h,
        d_k=d_k,
        d_v=d_v,
        conv_ch=conv_ch,
        ring_size=ring_size,
        state_indices=torch.tensor([3, -1, 1], device=device, dtype=torch.int32),
        conv_w=(torch.randn((conv_ch, kernel_size), generator=gen) * 0.25).to(
            device=device, dtype=torch.bfloat16
        ),
        conv_b=(torch.randn((conv_ch,), generator=gen) * 0.1).to(
            device=device, dtype=torch.bfloat16
        ),
        a_log=(torch.randn((h_v,), generator=gen) * 0.2).to(device=device, dtype=torch.float32),
        dt_bias=(torch.randn((h_v,), generator=gen) * 0.2).to(device=device, dtype=torch.float32),
        o_norm_w=(torch.randn((h_v, d_v), generator=gen) * 0.2 + 1.0).to(
            device=device, dtype=torch.bfloat16
        ),
        st_act=st0,
        st_ref=st0.clone(),
        cs_act=cs0,
        cs_ref=cs0.clone(),
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ring_size", [8, 7])
@pytest.mark.parametrize("kernel_size", [1, 4])
def test_gated_delta_product_mistral5_fused_conv_prefill_decode_mtp_parity(
    device: str,
    ring_size: int,
    kernel_size: int,
) -> None:
    """End-to-end Mistral 5 Nano GDP flow: prefill -> decode -> MTP verify + pending replay."""
    fx = _make_mistral5_gdp_fixture(device, ring_size, kernel_size)
    cpos = torch.zeros((fx.batch,), device=device, dtype=torch.int32)
    common = {
        "a_log": fx.a_log,
        "dt_bias": fx.dt_bias,
        "decay_lower_bound": -4.0,
        "state_indices": fx.state_indices,
        "conv_weight": fx.conv_w,
        "conv_bias": fx.conv_b,
    }

    with torch.inference_mode():
        # Stage 1: Chunked prefill (T = 22: splits a token across the 64-micro-step boundary).
        q_pf, k_pf, v_pf, a_pf, b_pf, norm_pf = fx.slice_step(22, 1)
        out_pf_act = gated_delta_net(
            q_pf,
            k_pf,
            v_pf,
            a_pf,
            b_pf,
            norm=norm_pf,
            state=fx.st_act,
            conv_state=fx.cs_act,
            conv_state_pos=cpos,
            commit=True,
            **common,
        )
        out_pf_ref = gated_delta_net_reference(
            q_pf,
            k_pf,
            v_pf,
            a_pf,
            b_pf,
            norm=norm_pf,
            state=fx.st_ref,
            conv_state=fx.cs_ref,
            conv_state_pos=cpos,
            commit=True,
            **common,
        )
        torch.testing.assert_close(out_pf_act, out_pf_ref, rtol=6e-2, atol=8e-2)
        torch.testing.assert_close(fx.st_act, fx.st_ref, rtol=4e-2, atol=4e-2)
        torch.testing.assert_close(fx.cs_act, fx.cs_ref, rtol=0.0, atol=0.0)
        cpos = (cpos + 22) % ring_size

        # Stage 2: Single-token fused decode (single kernel launch!).
        q_d, k_d, v_d, a_d, b_d, norm_d = fx.slice_step(1, 2)
        out_d_act, launched_d = _record_triton_launches(
            lambda: gated_delta_net(
                q_d,
                k_d,
                v_d,
                a_d,
                b_d,
                norm=norm_d,
                state=fx.st_act,
                conv_state=fx.cs_act,
                conv_state_pos=cpos,
                commit=True,
                **common,
            )
        )
        assert isinstance(out_d_act, torch.Tensor)
        assert launched_d == ["gdn_recurrent_kernel"], launched_d
        out_d_ref = gated_delta_net_reference(
            q_d,
            k_d,
            v_d,
            a_d,
            b_d,
            norm=norm_d,
            state=fx.st_ref,
            conv_state=fx.cs_ref,
            conv_state_pos=cpos,
            commit=True,
            **common,
        )
        torch.testing.assert_close(out_d_act, out_d_ref, rtol=4e-2, atol=5e-2)
        torch.testing.assert_close(fx.st_act, fx.st_ref, rtol=4e-2, atol=4e-2)
        torch.testing.assert_close(fx.cs_act, fx.cs_ref, rtol=0.0, atol=0.0)
        cpos = (cpos + 1) % ring_size

        # Stage 3: Two back-to-back 4-token MTP speculative verify rounds with update_pending=True.
        t_v = 4
        pk_act = torch.zeros(
            (fx.batch, t_v, fx.h_k, fx.n_h, fx.d_k), device=device, dtype=torch.bfloat16
        )
        pv_act = torch.zeros(
            (fx.batch, t_v, fx.h_v, fx.n_h, fx.d_v), device=device, dtype=torch.bfloat16
        )
        pg_act = torch.zeros((fx.batch, t_v, fx.h_v), device=device, dtype=torch.bfloat16)
        pb_act = torch.zeros((fx.batch, t_v, fx.h_v, fx.n_h), device=device, dtype=torch.bfloat16)
        pk_ref, pv_ref, pg_ref, pb_ref = (
            pk_act.clone(),
            pv_act.clone(),
            pg_act.clone(),
            pb_act.clone(),
        )
        for rnd, plen_vals in enumerate(([0, 0, 0], [3, 2, 4])):
            plen = torch.tensor(plen_vals, device=device, dtype=torch.int32)
            q_v, k_v, v_v, a_v, b_v, norm_v = fx.slice_step(t_v, 10 + rnd)
            verify_kwargs = {
                "norm": norm_v,
                "pending_len": plen,
                "commit": False,
                "update_pending": True,
                "conv_state_pos": cpos,
                **common,
            }

            def _run_verify(
                q_: torch.Tensor = q_v,
                k_: torch.Tensor = k_v,
                v_: torch.Tensor = v_v,
                a_: torch.Tensor = a_v,
                b_: torch.Tensor = b_v,
                kw: dict[str, object] = verify_kwargs,
            ) -> torch.Tensor:
                return gated_delta_net(
                    q_,
                    k_,
                    v_,
                    a_,
                    b_,
                    state=fx.st_act,
                    pending_key=pk_act,
                    pending_value=pv_act,
                    pending_g=pg_act,
                    pending_beta=pb_act,
                    conv_state=fx.cs_act,
                    **kw,  # type: ignore[arg-type]
                )

            out_v_act, launched_v = _record_triton_launches(_run_verify)
            assert isinstance(out_v_act, torch.Tensor)
            # Fused conv1d + pending replay + multi-step GDP stays in one recurrent launch;
            # targets skipping split-V norm on seq_len > 1 only append rms_norm_kernel.
            assert launched_v in (
                ["gdn_recurrent_kernel"],
                ["gdn_recurrent_kernel", "rms_norm_kernel"],
            ), launched_v
            out_v_ref = gated_delta_net_reference(
                q_v,
                k_v,
                v_v,
                a_v,
                b_v,
                norm=norm_v,
                state=fx.st_ref,
                pending_key=pk_ref,
                pending_value=pv_ref,
                pending_g=pg_ref,
                pending_beta=pb_ref,
                pending_len=plen,
                commit=False,
                update_pending=True,
                conv_state=fx.cs_ref,
                conv_state_pos=cpos,
                **common,
            )
            torch.testing.assert_close(out_v_act, out_v_ref, rtol=4e-2, atol=5e-2)
            torch.testing.assert_close(fx.st_act, fx.st_ref, rtol=4e-2, atol=4e-2)
            torch.testing.assert_close(pk_act, pk_ref, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(pv_act, pv_ref, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(pg_act, pg_ref, rtol=0.0, atol=0.0)
            torch.testing.assert_close(pb_act, pb_ref, rtol=0.0, atol=0.0)
            cpos = (cpos + torch.tensor([3, 2, 4], device=device, dtype=torch.int32)) % ring_size


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_product_opcheck_and_dynamic_compile(device: str) -> None:
    """Verify opcheck and single-graph dynamic torch.compile for multi-step GDP."""
    batch, h_k, h_v, n_h, d_k, d_v = 2, 4, 4, 3, 128, 64
    conv_ch = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
    q, k, v, _, _ = _make_gdp_inputs(
        batch, 4, h_k, h_v, n_h, d_k, d_v, device=device, dtype=torch.bfloat16, seed=5700
    )
    a = torch.randn((batch, 4, h_v), device=device, dtype=torch.bfloat16) * 0.5
    b = torch.randn((batch, 4, h_v, n_h), device=device, dtype=torch.bfloat16) * 0.5
    a_log = torch.randn((h_v,), device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn((h_v,), device=device, dtype=torch.float32) * 0.2
    nw = torch.randn((h_v, d_v), device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    ng = torch.randn((batch, 4, h_v, d_v), device=device, dtype=torch.bfloat16) * 0.5
    cw = torch.randn((conv_ch, 4), device=device, dtype=torch.bfloat16) * 0.2
    cs0 = torch.randn((batch, 8, conv_ch), device=device, dtype=torch.bfloat16) * 0.2
    cpos = torch.tensor([2, 5], device=device, dtype=torch.int32)
    st0 = torch.randn((batch, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.1
    pk0 = torch.randn((batch, 4, h_k, n_h, d_k), device=device, dtype=torch.bfloat16) * 0.2
    pv0 = torch.randn((batch, 4, h_v, n_h, d_v), device=device, dtype=torch.bfloat16) * 0.2
    pg0 = torch.randn((batch, 4, h_v), device=device, dtype=torch.bfloat16) * 0.2
    pb0 = torch.randn((batch, 4, h_v, n_h), device=device, dtype=torch.bfloat16) * 0.2
    plen = torch.tensor([2, 3], device=device, dtype=torch.int32)

    with torch.inference_mode():
        # 1. torch.library.opcheck on 5-D GDP with pending + conv + norm_before_gate=False + lb.
        torch.library.opcheck(
            torch.ops.piper_kernels.gated_delta_net.default,
            (
                q,
                k,
                v,
                a,
                b,
                None,
                True,
                1e-6,
                st0.clone(),
                None,
                pk0.clone(),
                pv0.clone(),
                pg0.clone(),
                pb0.clone(),
                plen,
                False,
                a_log,
                dt_bias,
                nw,
                1e-5,
                0.0,
                ng,
                "silu",
                cw,
                None,
                cs0.clone(),
                cpos,
                1,
                "silu",
                True,
                False,
                -4.0,
            ),
            test_utils=("test_schema", "test_faketensor"),
        )

        # 2. torch.compile(fullgraph=True, dynamic=True) spanning recurrent & chunked WY (1 frame).
        torch.compiler.reset()
        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(
            lambda q_, k_, v_, a_, b_, ng_, st_: gated_delta_net(
                q_,
                k_,
                v_,
                a_,
                b_,
                a_log=a_log,
                dt_bias=dt_bias,
                decay_lower_bound=-4.0,
                norm=Norm.rms(nw, eps=1e-5, gate=ng_, gate_type="silu", norm_before_gate=False),
                state=st_,
                commit=True,
            ),
            backend=counter,
            fullgraph=True,
            dynamic=True,
        )
        for dyn_b, dyn_t in ((5, 7), (3, 22), (2, 65)):
            qd, kd, vd, _, _ = _make_gdp_inputs(
                dyn_b,
                dyn_t,
                h_k,
                h_v,
                n_h,
                d_k,
                d_v,
                device=device,
                dtype=torch.bfloat16,
                seed=5710 + dyn_t,
            )
            ad = torch.randn((dyn_b, dyn_t, h_v), device=device, dtype=torch.bfloat16) * 0.5
            bd = torch.randn((dyn_b, dyn_t, h_v, n_h), device=device, dtype=torch.bfloat16) * 0.5
            ngd = torch.randn((dyn_b, dyn_t, h_v, d_v), device=device, dtype=torch.bfloat16) * 0.5
            st_c = torch.zeros((dyn_b, h_v, d_k, d_v), device=device, dtype=torch.float32)
            st_r = st_c.clone()
            out_c = compiled(qd, kd, vd, ad, bd, ngd, st_c)
            out_r = gated_delta_net_reference(
                qd,
                kd,
                vd,
                ad,
                bd,
                a_log=a_log,
                dt_bias=dt_bias,
                decay_lower_bound=-4.0,
                norm=Norm.rms(nw, eps=1e-5, gate=ngd, gate_type="silu", norm_before_gate=False),
                state=st_r,
                commit=True,
            )
            torch.testing.assert_close(out_c, out_r, rtol=6e-2, atol=8e-2)
            torch.testing.assert_close(st_c, st_r, rtol=4e-2, atol=4e-2)
        assert counter.frame_count == 1


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_product_cudagraph(device: str) -> None:
    """Verify single-graph CUDA Graph capture & replay for 4-token MTP GDP verify."""
    batch, h_k, h_v, n_h, d_k, d_v = 2, 4, 4, 3, 128, 64
    conv_ch = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
    q, k, v, _, _ = _make_gdp_inputs(
        batch, 4, h_k, h_v, n_h, d_k, d_v, device=device, dtype=torch.bfloat16, seed=5750
    )
    a = torch.randn((batch, 4, h_v), device=device, dtype=torch.bfloat16) * 0.5
    b = torch.randn((batch, 4, h_v, n_h), device=device, dtype=torch.bfloat16) * 0.5
    a_log = torch.randn((h_v,), device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn((h_v,), device=device, dtype=torch.float32) * 0.2
    nw = torch.randn((h_v, d_v), device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    ng = torch.randn((batch, 4, h_v, d_v), device=device, dtype=torch.bfloat16) * 0.5
    cw = torch.randn((conv_ch, 4), device=device, dtype=torch.bfloat16) * 0.2
    cs0 = torch.randn((batch, 8, conv_ch), device=device, dtype=torch.bfloat16) * 0.2
    cpos = torch.tensor([2, 5], device=device, dtype=torch.int32)
    st0 = torch.randn((batch, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.1
    pk0 = torch.randn((batch, 4, h_k, n_h, d_k), device=device, dtype=torch.bfloat16) * 0.2
    pv0 = torch.randn((batch, 4, h_v, n_h, d_v), device=device, dtype=torch.bfloat16) * 0.2
    pg0 = torch.randn((batch, 4, h_v), device=device, dtype=torch.bfloat16) * 0.2
    pb0 = torch.randn((batch, 4, h_v, n_h), device=device, dtype=torch.bfloat16) * 0.2
    plen = torch.tensor([2, 3], device=device, dtype=torch.int32)
    norm_cg = Norm.rms(nw, eps=1e-5, gate=ng, gate_type="silu", norm_before_gate=False)
    common = {
        "a_log": a_log,
        "dt_bias": dt_bias,
        "decay_lower_bound": -4.0,
        "norm": norm_cg,
        "pending_len": plen,
        "commit": False,
        "update_pending": True,
        "conv_weight": cw,
        "conv_state_pos": cpos,
    }

    with torch.inference_mode():
        st_cg = st0.clone()
        cs_cg = cs0.clone()
        pk_cg, pv_cg, pg_cg, pb_cg = pk0.clone(), pv0.clone(), pg0.clone(), pb0.clone()
        _ = gated_delta_net(
            q,
            k,
            v,
            a,
            b,
            state=st_cg.clone(),
            pending_key=pk_cg.clone(),
            pending_value=pv_cg.clone(),
            pending_g=pg_cg.clone(),
            pending_beta=pb_cg.clone(),
            conv_state=cs_cg.clone(),
            **common,
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cg_out = gated_delta_net(
                q,
                k,
                v,
                a,
                b,
                state=st_cg,
                pending_key=pk_cg,
                pending_value=pv_cg,
                pending_g=pg_cg,
                pending_beta=pb_cg,
                conv_state=cs_cg,
                **common,
            )
        st_cg.copy_(st0)
        cs_cg.copy_(cs0)
        pk_cg.copy_(pk0)
        pv_cg.copy_(pv0)
        pg_cg.copy_(pg0)
        pb_cg.copy_(pb0)
        graph.replay()
        torch.cuda.synchronize()

        st_ref, cs_ref = st0.clone(), cs0.clone()
        pk_ref, pv_ref, pg_ref, pb_ref = pk0.clone(), pv0.clone(), pg0.clone(), pb0.clone()
        cg_ref = gated_delta_net_reference(
            q,
            k,
            v,
            a,
            b,
            state=st_ref,
            pending_key=pk_ref,
            pending_value=pv_ref,
            pending_g=pg_ref,
            pending_beta=pb_ref,
            conv_state=cs_ref,
            **common,
        )
        torch.testing.assert_close(cg_out, cg_ref, rtol=4e-2, atol=5e-2)
        torch.testing.assert_close(st_cg, st_ref, rtol=4e-2, atol=4e-2)
        torch.testing.assert_close(cs_cg, cs_ref, rtol=0.0, atol=0.0)
        torch.testing.assert_close(pk_cg, pk_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(pv_cg, pv_ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_product_unfused_conv_fallback_and_zerocopy_pack(device: str) -> None:
    """Verify unfused asymmetric conv fallback (dilation=2, tight ring, activation=None)."""
    batch, seq_len, h_k, h_v, n_h, d_k, d_v = 2, 4, 2, 4, 3, 64, 64
    q_dim = h_k * d_k
    k_dim = h_k * n_h * d_k
    v_dim = h_v * n_h * d_v
    conv_ch = q_dim + k_dim + v_dim
    qkv = torch.randn((batch, seq_len, conv_ch), device=device, dtype=torch.bfloat16) * 0.5
    q = qkv[:, :, :q_dim].view(batch, seq_len, h_k, d_k)
    k = qkv[:, :, q_dim : q_dim + k_dim].view(batch, seq_len, h_k, n_h, d_k)
    v = qkv[:, :, q_dim + k_dim :].view(batch, seq_len, h_v, n_h, d_v)

    g = (
        -torch.nn.functional.softplus(
            torch.randn((batch, seq_len, h_v), device=device, dtype=torch.float32)
        )
        * 0.25
    )
    beta = torch.sigmoid(
        torch.randn((batch, seq_len, h_v, n_h), device=device, dtype=torch.float32)
    )
    cw = torch.randn((conv_ch, 4), device=device, dtype=torch.bfloat16) * 0.2
    # dilation=2 and activation=None exercises the standalone causal_conv1d -> recurrent path.
    ring_size = 7  # (4 - 1) * 2 + 1
    cs_act = torch.randn((batch, ring_size, conv_ch), device=device, dtype=torch.bfloat16) * 0.2
    cs_ref = cs_act.clone()
    cpos = torch.tensor([1, 4], device=device, dtype=torch.int32)
    st_act = torch.zeros((batch, h_v, d_k, d_v), device=device, dtype=torch.float32)
    st_ref = st_act.clone()

    launched: list[str] = []
    conv_input_ptrs: list[int] = []
    jit_cls = triton.runtime.JITFunction
    orig_getitem = jit_cls.__getitem__

    def _wrapped_getitem(self: object, grid: object) -> object:
        runner = orig_getitem(self, grid)  # type: ignore[arg-type]

        def _launch(*args: object, **kwargs: object) -> object:
            name = getattr(self, "__name__", str(self))
            launched.append(name)
            if name == "causal_conv1d_step_kernel" and args and isinstance(args[0], torch.Tensor):
                conv_input_ptrs.append(args[0].data_ptr())
            return runner(*args, **kwargs)

        return _launch

    with torch.inference_mode():
        jit_cls.__getitem__ = _wrapped_getitem  # type: ignore[method-assign]
        try:
            out_act = gated_delta_net(
                q,
                k,
                v,
                g,
                beta,
                state=st_act,
                commit=True,
                conv_weight=cw,
                conv_state=cs_act,
                conv_state_pos=cpos,
                conv_dilation=2,
                conv_activation=None,
            )
        finally:
            jit_cls.__getitem__ = orig_getitem  # type: ignore[method-assign]
        out_ref = gated_delta_net_reference(
            q,
            k,
            v,
            g,
            beta,
            state=st_ref,
            commit=True,
            conv_weight=cw,
            conv_state=cs_ref,
            conv_state_pos=cpos,
            conv_dilation=2,
            conv_activation=None,
        )
    assert launched == ["causal_conv1d_step_kernel", "gdn_recurrent_kernel"], launched
    assert conv_input_ptrs == [qkv.data_ptr()]
    torch.testing.assert_close(out_act, out_ref, rtol=4e-2, atol=4e-2)
    torch.testing.assert_close(st_act, st_ref, rtol=4e-2, atol=4e-2)
    torch.testing.assert_close(cs_act, cs_ref, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", _DEVICES)
def test_gated_delta_product_edge_paths_parity(device: str) -> None:
    """Cover pending decay clamping, 5-D chunked prefill + pending, and d_v=128 split-V norm."""
    batch, h_k, h_v, n_h, d_k = 2, 2, 4, 3, 128

    with torch.inference_mode():
        # 1. decay_lower_bound actively binding inside pending replay (both n_h=1 and n_h=3).
        d_v = 64
        lb = -0.3
        for cur_nh in (1, n_h):
            q, k, v, _, beta = _make_gdp_inputs(
                batch,
                4,
                h_k,
                h_v,
                cur_nh,
                d_k,
                d_v,
                device=device,
                dtype=torch.bfloat16,
                seed=5810 + cur_nh,
            )
            _, pk, pv, _, pb = _make_gdp_inputs(
                batch,
                3,
                h_k,
                h_v,
                cur_nh,
                d_k,
                d_v,
                device=device,
                dtype=torch.bfloat16,
                seed=5820 + cur_nh,
            )
            if cur_nh == 1:
                k, v, beta = k.squeeze(3), v.squeeze(3), beta.squeeze(3)
                pk, pv, pb = pk.squeeze(3), pv.squeeze(3), pb.squeeze(3)
            g_mild = torch.full((batch, 4, h_v), -0.1, device=device, dtype=torch.float32)
            # Pending decay well below lb so clamping inside pending replay strictly changes state.
            pg_deep = torch.full((batch, 3, h_v), -10.0, device=device, dtype=torch.float32)
            plen = torch.tensor([3, 2], device=device, dtype=torch.int32)
            st0 = torch.randn((batch, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.3
            st_act, st_ref, st_unclamped = st0.clone(), st0.clone(), st0.clone()
            out_act = gated_delta_net(
                q,
                k,
                v,
                g_mild,
                beta,
                decay_lower_bound=lb,
                state=st_act,
                pending_key=pk,
                pending_value=pv,
                pending_g=pg_deep,
                pending_beta=pb,
                pending_len=plen,
                commit=False,
            )
            out_ref = gated_delta_net_reference(
                q,
                k,
                v,
                g_mild,
                beta,
                decay_lower_bound=lb,
                state=st_ref,
                pending_key=pk,
                pending_value=pv,
                pending_g=pg_deep,
                pending_beta=pb,
                pending_len=plen,
                commit=False,
            )
            out_unclamped = gated_delta_net_reference(
                q,
                k,
                v,
                g_mild,
                beta,
                state=st_unclamped,
                pending_key=pk,
                pending_value=pv,
                pending_g=pg_deep,
                pending_beta=pb,
                pending_len=plen,
                commit=False,
            )
            torch.testing.assert_close(out_act, out_ref, rtol=4e-2, atol=5e-2)
            torch.testing.assert_close(st_act, st_ref, rtol=4e-2, atol=4e-2)
            assert (out_act - out_unclamped).abs().max().item() > 1e-2
            assert (st_act - st_unclamped).abs().max().item() > 1e-2

        # 2. 5-D chunked prefill (seq_len >= 16) combined with pending_* + update_pending=True.
        seq_pf = 22
        q_pf, k_pf, v_pf, g_pf, b_pf = _make_gdp_inputs(
            batch, seq_pf, h_k, h_v, n_h, d_k, d_v, device=device, dtype=torch.bfloat16, seed=5830
        )
        _, pk_pf, pv_pf, pg_pf, pb_pf = _make_gdp_inputs(
            batch, seq_pf, h_k, h_v, n_h, d_k, d_v, device=device, dtype=torch.bfloat16, seed=5831
        )
        plen_pf = torch.tensor([3, 5], device=device, dtype=torch.int32)
        st0_pf = torch.randn((batch, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.2
        st_pf_act, st_pf_ref = st0_pf.clone(), st0_pf.clone()
        pk_a, pv_a, pg_a, pb_a = pk_pf.clone(), pv_pf.clone(), pg_pf.clone(), pb_pf.clone()
        pk_r, pv_r, pg_r, pb_r = pk_pf.clone(), pv_pf.clone(), pg_pf.clone(), pb_pf.clone()
        out_pf_act = gated_delta_net(
            q_pf,
            k_pf,
            v_pf,
            g_pf,
            b_pf,
            decay_lower_bound=-4.0,
            state=st_pf_act,
            pending_key=pk_a,
            pending_value=pv_a,
            pending_g=pg_a,
            pending_beta=pb_a,
            pending_len=plen_pf,
            commit=False,
            update_pending=True,
        )
        out_pf_ref = gated_delta_net_reference(
            q_pf,
            k_pf,
            v_pf,
            g_pf,
            b_pf,
            decay_lower_bound=-4.0,
            state=st_pf_ref,
            pending_key=pk_r,
            pending_value=pv_r,
            pending_g=pg_r,
            pending_beta=pb_r,
            pending_len=plen_pf,
            commit=False,
            update_pending=True,
        )
        torch.testing.assert_close(out_pf_act, out_pf_ref, rtol=6e-2, atol=8e-2)
        torch.testing.assert_close(st_pf_act, st_pf_ref, rtol=4e-2, atol=4e-2)
        torch.testing.assert_close(pk_a, pk_r, rtol=0.0, atol=0.0)
        torch.testing.assert_close(pv_a, pv_r, rtol=0.0, atol=0.0)
        torch.testing.assert_close(pg_a, pg_r, rtol=0.0, atol=0.0)
        torch.testing.assert_close(pb_a, pb_r, rtol=0.0, atol=0.0)

        # 3. Multi-step d_v=128 with Norm.rms across decode, verify, and prefill.
        d_v_wide = 128
        nw_wide = torch.randn((h_v, d_v_wide), device=device, dtype=torch.bfloat16) * 0.2 + 1.0
        for seq_w in (1, 4, 22):
            qw, kw, vw, gw, bw = _make_gdp_inputs(
                batch,
                seq_w,
                h_k,
                h_v,
                n_h,
                d_k,
                d_v_wide,
                device=device,
                dtype=torch.bfloat16,
                seed=5840 + seq_w,
            )
            zw = (
                torch.randn((batch, seq_w, h_v, d_v_wide), device=device, dtype=torch.bfloat16)
                * 0.5
            )
            norm_w = Norm.rms(nw_wide, eps=1e-5, gate=zw, gate_type="silu", norm_before_gate=False)
            st_w0 = (
                torch.randn((batch, h_v, d_k, d_v_wide), device=device, dtype=torch.float32) * 0.1
            )
            st_wa, st_wr = st_w0.clone(), st_w0.clone()
            out_wa = gated_delta_net(qw, kw, vw, gw, bw, norm=norm_w, state=st_wa, commit=True)
            out_wr = gated_delta_net_reference(
                qw, kw, vw, gw, bw, norm=norm_w, state=st_wr, commit=True
            )
            torch.testing.assert_close(out_wa, out_wr, rtol=6e-2, atol=8e-2)
            torch.testing.assert_close(st_wa, st_wr, rtol=4e-2, atol=4e-2)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    ("seq_len", "n_h", "d_v", "indexed"),
    [
        pytest.param(16, 1, 128, False, id="gdn-seq16-unindexed"),
        pytest.param(16, 1, 128, True, id="gdn-seq16-indexed"),
        pytest.param(16, 3, 64, False, id="gdp-seq16-unindexed"),
        pytest.param(16, 3, 64, True, id="gdp-seq16-indexed"),
        pytest.param(20, 1, 128, True, id="gdn-seq20-indexed-pending-fused-conv"),
    ],
)
def test_gated_delta_net_speculative_verify_fuses_conv_and_recurrent(
    device: str,
    seq_len: int,
    n_h: int,
    d_v: int,
    indexed: bool,
) -> None:
    """Verify 16-token GDN/GDP & indexed pending replay stay on 1-kernel fused conv+recurrent."""
    torch.manual_seed(5900 + seq_len + n_h * 17 + int(indexed))
    batch, h_k, h_v, d_k = 2, 2, 4, 128
    ring_size = 32
    c_dim = (1 + n_h) * h_k * d_k + n_h * h_v * d_v
    if n_h == 1:
        q, k, v, g, beta = _make_inputs(
            batch, seq_len, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, seed=5901
        )
        _, pk, pv, pg, pb = _make_inputs(
            batch, seq_len, h_k, h_v, d_k, d_v, device=device, dtype=torch.bfloat16, seed=5902
        )
    else:
        q, k, v, g, beta = _make_gdp_inputs(
            batch, seq_len, h_k, h_v, n_h, d_k, d_v, device=device, dtype=torch.bfloat16, seed=5903
        )
        _, pk, pv, pg, pb = _make_gdp_inputs(
            batch, seq_len, h_k, h_v, n_h, d_k, d_v, device=device, dtype=torch.bfloat16, seed=5904
        )
    assert g is not None
    assert pg is not None
    cw = torch.randn((c_dim, 4), device=device, dtype=torch.bfloat16) * 0.2
    cb = torch.randn((c_dim,), device=device, dtype=torch.bfloat16) * 0.05
    slots = torch.tensor([2, -1], device=device, dtype=torch.int32) if indexed else None
    num_slots = 4 if indexed else batch
    st0 = torch.randn((num_slots, h_v, d_k, d_v), device=device, dtype=torch.float32) * 0.1
    cs0 = torch.randn((num_slots, ring_size, c_dim), device=device, dtype=torch.bfloat16) * 0.2
    cpos = torch.tensor([5, 9], device=device, dtype=torch.int32)
    plen = torch.tensor([3, 2], device=device, dtype=torch.int32)

    st_a, st_r = st0.clone(), st0.clone()
    cs_a, cs_r = cs0.clone(), cs0.clone()
    pk_a, pv_a, pg_a, pb_a = pk.clone(), pv.clone(), pg.clone(), pb.clone()
    pk_r, pv_r, pg_r, pb_r = pk.clone(), pv.clone(), pg.clone(), pb.clone()

    with torch.inference_mode():
        out_a, launched = _record_triton_launches(
            lambda: gated_delta_net(
                q,
                k,
                v,
                g,
                beta,
                state=st_a,
                state_indices=slots,
                pending_key=pk_a,
                pending_value=pv_a,
                pending_g=pg_a,
                pending_beta=pb_a,
                pending_len=plen,
                commit=False,
                conv_weight=cw,
                conv_bias=cb,
                conv_state=cs_a,
                conv_state_pos=cpos,
                update_pending=True,
            )
        )
        out_r = gated_delta_net_reference(
            q,
            k,
            v,
            g,
            beta,
            state=st_r,
            state_indices=slots,
            pending_key=pk_r,
            pending_value=pv_r,
            pending_g=pg_r,
            pending_beta=pb_r,
            pending_len=plen,
            commit=False,
            conv_weight=cw,
            conv_bias=cb,
            conv_state=cs_r,
            conv_state_pos=cpos,
            update_pending=True,
        )

    assert launched == ["gdn_recurrent_kernel"], launched
    torch.testing.assert_close(out_a, out_r, rtol=4e-2, atol=5e-2)
    torch.testing.assert_close(st_a, st_r, rtol=3e-2, atol=3e-2)
    assert torch.equal(cs_a, cs_r)
    torch.testing.assert_close(pk_a, pk_r, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(pv_a, pv_r, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(pg_a, pg_r, rtol=0.0, atol=0.0)
    torch.testing.assert_close(pb_a, pb_r, rtol=0.0, atol=0.0)

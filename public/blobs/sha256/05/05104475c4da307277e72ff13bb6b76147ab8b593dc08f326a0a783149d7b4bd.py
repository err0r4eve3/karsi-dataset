import math
import torch
import triton
import triton.language as tl

_INV_LN2 = 1.4426950408889634


@triton.jit
def _dsa_kernel(
    Qn_ptr, Qp_ptr, Kc_ptr, Kp_ptr, Idx_ptr, Out_ptr, Lse_ptr,
    sm_scale_log2e, T,
    H: tl.constexpr, DC: tl.constexpr, DP: tl.constexpr,
    TOPK: tl.constexpr, BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0)
    offs_h = tl.arange(0, H)
    offs_dc = tl.arange(0, DC)
    offs_dp = tl.arange(0, DP)

    qn = tl.load(Qn_ptr + t * (H * DC) + offs_h[:, None] * DC + offs_dc[None, :])
    qp = tl.load(Qp_ptr + t * (H * DP) + offs_h[:, None] * DP + offs_dp[None, :])

    m = tl.full([H], float("-inf"), tl.float32)
    l = tl.zeros([H], tl.float32)
    acc = tl.zeros([H, DC], tl.float32)

    idx_base = Idx_ptr + t * TOPK
    for kb in range(0, TOPK, BLOCK_K):
        k_offs = kb + tl.arange(0, BLOCK_K)
        idx = tl.load(idx_base + k_offs)
        valid = idx >= 0
        safe = tl.where(valid, idx, 0)

        kc = tl.load(Kc_ptr + safe[:, None] * DC + offs_dc[None, :],
                     mask=valid[:, None], other=0.0)
        kp = tl.load(Kp_ptr + safe[:, None] * DP + offs_dp[None, :],
                     mask=valid[:, None], other=0.0)

        s = tl.dot(qn, tl.trans(kc), out_dtype=tl.float32) + tl.dot(qp, tl.trans(kp), out_dtype=tl.float32)
        s = s * sm_scale_log2e
        s = tl.where(valid[None, :], s, float("-inf"))

        rowmax = tl.max(s, axis=1)
        m_new = tl.maximum(m, rowmax)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kc, out_dtype=tl.float32)
        m = m_new

    lse = m + tl.log2(l)
    safe_l = tl.where(l > 0.0, l, 1.0)
    out = acc / safe_l[:, None]
    tl.store(Out_ptr + t * (H * DC) + offs_h[:, None] * DC + offs_dc[None, :],
             out.to(tl.bfloat16))
    tl.store(Lse_ptr + t * H + offs_h, lse)


@torch.no_grad()
def run(q_nope, q_pe, ckv_cache, kpe_cache, sparse_indices, sm_scale):
    T, H, DC = q_nope.shape
    DP = q_pe.shape[-1]
    TOPK = sparse_indices.shape[-1]

    Kc = ckv_cache.reshape(-1, DC)
    Kp = kpe_cache.reshape(-1, DP)

    out = torch.empty_like(q_nope)
    lse = torch.empty((T, H), device=q_nope.device, dtype=torch.float32)

    sm_scale_log2e = float(sm_scale) * _INV_LN2
    _dsa_kernel[(T,)](
        q_nope, q_pe, Kc, Kp, sparse_indices, out, lse,
        sm_scale_log2e, T,
        H=H, DC=DC, DP=DP, TOPK=TOPK, BLOCK_K=32,
        num_warps=2, num_stages=1,
    )
    return out, lse

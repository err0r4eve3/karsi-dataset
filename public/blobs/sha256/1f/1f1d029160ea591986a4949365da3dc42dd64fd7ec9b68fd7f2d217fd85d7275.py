import math
import torch
import torch.nn as nn
import triton
import triton.language as tl

INV_2PI = tl.constexpr(1.0 / (2.0 * math.pi))


@triton.jit
def _fused_qkv_rope_kernel(
    QKV_PTR,
    POS_PTR,
    BIAS_PTR,
    Q_OUT_PTR,
    K_OUT_PTR,
    V_OUT_PTR,
    total_dim,
    h_q,
    h_qk,
    h_all,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    PASS_DIM: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    NEG_LOG2_BASE_SCALE: tl.constexpr,
    IS_T1: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_PASS: tl.constexpr,
    MASK_HALF: tl.constexpr,
    MASK_PASS: tl.constexpr,
    MASK_HEAD: tl.constexpr,
    SINGLE_QK_OUT: tl.constexpr,
    SINGLE_QKV_OUT: tl.constexpr,
):
    pid = tl.program_id(0)
    out_dtype = QKV_PTR.dtype.element_ty

    if SINGLE_QK_OUT:
        pos = tl.load(POS_PTR).to(tl.float32)
        offs_h = tl.arange(0, BLOCK_HALF)
        h0 = pid * 2
        h1 = h0 + 1
        has_h1 = h1 < h_qk
        base0 = h0.to(tl.int64) * HEAD_DIM
        base1 = h1.to(tl.int64) * HEAD_DIM

        if MASK_HALF:
            m_h = offs_h < HALF_D
            x1_0 = tl.load(QKV_PTR + base0 + offs_h, mask=m_h, other=0.0)
            x2_0 = tl.load(QKV_PTR + base0 + HALF_D + offs_h, mask=m_h, other=0.0)
            if has_h1:
                x1_1 = tl.load(QKV_PTR + base1 + offs_h, mask=m_h, other=0.0)
                x2_1 = tl.load(QKV_PTR + base1 + HALF_D + offs_h, mask=m_h, other=0.0)
        else:
            x1_0 = tl.load(QKV_PTR + base0 + offs_h)
            x2_0 = tl.load(QKV_PTR + base0 + HALF_D + offs_h)
            if has_h1:
                x1_1 = tl.load(QKV_PTR + base1 + offs_h)
                x2_1 = tl.load(QKV_PTR + base1 + HALF_D + offs_h)

        exp_arg = offs_h.to(tl.float32) * NEG_LOG2_BASE_SCALE
        inv_freq = tl.inline_asm_elementwise(
            "v_exp_f32 $0, $1", "=v,v", [exp_arg], dtype=tl.float32, is_pure=True, pack=1
        )
        turns = pos * inv_freq * INV_2PI
        turns = tl.inline_asm_elementwise(
            "v_fract_f32 $0, $1", "=v,v", [turns], dtype=tl.float32, is_pure=True, pack=1
        )
        c = tl.inline_asm_elementwise(
            "v_cos_f32 $0, $1", "=v,v", [turns], dtype=tl.float32, is_pure=True, pack=1
        )
        s = tl.inline_asm_elementwise(
            "v_sin_f32 $0, $1", "=v,v", [turns], dtype=tl.float32, is_pure=True, pack=1
        )

        x1_0f = x1_0.to(tl.float32)
        x2_0f = x2_0.to(tl.float32)
        o1_0 = (x1_0f * c - x2_0f * s).to(out_dtype)
        o2_0 = (x2_0f * c + x1_0f * s).to(out_dtype)

        if MASK_HALF:
            tl.store(Q_OUT_PTR + base0 + offs_h, o1_0, mask=m_h)
            tl.store(Q_OUT_PTR + base0 + HALF_D + offs_h, o2_0, mask=m_h)
        else:
            tl.store(Q_OUT_PTR + base0 + offs_h, o1_0)
            tl.store(Q_OUT_PTR + base0 + HALF_D + offs_h, o2_0)

        if has_h1:
            x1_1f = x1_1.to(tl.float32)
            x2_1f = x2_1.to(tl.float32)
            o1_1 = (x1_1f * c - x2_1f * s).to(out_dtype)
            o2_1 = (x2_1f * c + x1_1f * s).to(out_dtype)
            if MASK_HALF:
                tl.store(Q_OUT_PTR + base1 + offs_h, o1_1, mask=m_h)
                tl.store(Q_OUT_PTR + base1 + HALF_D + offs_h, o2_1, mask=m_h)
            else:
                tl.store(Q_OUT_PTR + base1 + offs_h, o1_1)
                tl.store(Q_OUT_PTR + base1 + HALF_D + offs_h, o2_1)

        if HAS_PASS:
            offs_p = tl.arange(0, BLOCK_PASS)
            if MASK_PASS:
                m_p = offs_p < PASS_DIM
                xp0 = tl.load(QKV_PTR + base0 + ROPE_DIM + offs_p, mask=m_p, other=0.0)
                tl.store(Q_OUT_PTR + base0 + ROPE_DIM + offs_p, xp0, mask=m_p)
                if has_h1:
                    xp1 = tl.load(QKV_PTR + base1 + ROPE_DIM + offs_p, mask=m_p, other=0.0)
                    tl.store(Q_OUT_PTR + base1 + ROPE_DIM + offs_p, xp1, mask=m_p)
            else:
                xp0 = tl.load(QKV_PTR + base0 + ROPE_DIM + offs_p)
                tl.store(Q_OUT_PTR + base0 + ROPE_DIM + offs_p, xp0)
                if has_h1:
                    xp1 = tl.load(QKV_PTR + base1 + ROPE_DIM + offs_p)
                    tl.store(Q_OUT_PTR + base1 + ROPE_DIM + offs_p, xp1)
        return

    if IS_T1:
        t_idx = 0
        head_idx = pid
        pos = tl.load(POS_PTR).to(tl.float32)
    else:
        n_heads_launched = h_all if HAS_BIAS else h_qk
        t_idx = pid // n_heads_launched
        head_idx = pid % n_heads_launched
        pos = tl.load(POS_PTR + t_idx).to(tl.float32)

    in_head_base = t_idx.to(tl.int64) * total_dim + head_idx * HEAD_DIM
    bias_head_base = head_idx * HEAD_DIM

    if HAS_BIAS and head_idx >= h_qk:
        offs_d = tl.arange(0, BLOCK_HEAD)
        if MASK_HEAD:
            m_d = offs_d < HEAD_DIM
            xv = tl.load(QKV_PTR + in_head_base + offs_d, mask=m_d, other=0.0)
            bv = tl.load(BIAS_PTR + bias_head_base + offs_d, mask=m_d, other=0.0)
            ov = (xv + bv).to(out_dtype)
            if SINGLE_QKV_OUT:
                tl.store(Q_OUT_PTR + bias_head_base + offs_d, ov, mask=m_d)
            else:
                v_head = head_idx - h_qk
                v_base = t_idx.to(tl.int64) * ((h_all - h_qk) * HEAD_DIM) + v_head * HEAD_DIM
                tl.store(V_OUT_PTR + v_base + offs_d, ov, mask=m_d)
        else:
            xv = tl.load(QKV_PTR + in_head_base + offs_d)
            bv = tl.load(BIAS_PTR + bias_head_base + offs_d)
            ov = (xv + bv).to(out_dtype)
            if SINGLE_QKV_OUT:
                tl.store(Q_OUT_PTR + bias_head_base + offs_d, ov)
            else:
                v_head = head_idx - h_qk
                v_base = t_idx.to(tl.int64) * ((h_all - h_qk) * HEAD_DIM) + v_head * HEAD_DIM
                tl.store(V_OUT_PTR + v_base + offs_d, ov)
        return

    offs_h = tl.arange(0, BLOCK_HALF)
    if MASK_HALF:
        m_h = offs_h < HALF_D
        x1 = tl.load(QKV_PTR + in_head_base + offs_h, mask=m_h, other=0.0)
        x2 = tl.load(QKV_PTR + in_head_base + HALF_D + offs_h, mask=m_h, other=0.0)
        if HAS_BIAS:
            b1 = tl.load(BIAS_PTR + bias_head_base + offs_h, mask=m_h, other=0.0)
            b2 = tl.load(BIAS_PTR + bias_head_base + HALF_D + offs_h, mask=m_h, other=0.0)
            x1 = x1 + b1
            x2 = x2 + b2
    else:
        x1 = tl.load(QKV_PTR + in_head_base + offs_h)
        x2 = tl.load(QKV_PTR + in_head_base + HALF_D + offs_h)
        if HAS_BIAS:
            b1 = tl.load(BIAS_PTR + bias_head_base + offs_h)
            b2 = tl.load(BIAS_PTR + bias_head_base + HALF_D + offs_h)
            x1 = x1 + b1
            x2 = x2 + b2

    exp_arg = offs_h.to(tl.float32) * NEG_LOG2_BASE_SCALE
    inv_freq = tl.inline_asm_elementwise(
        "v_exp_f32 $0, $1", "=v,v", [exp_arg], dtype=tl.float32, is_pure=True, pack=1
    )
    turns = pos * inv_freq * INV_2PI
    turns = tl.inline_asm_elementwise(
        "v_fract_f32 $0, $1", "=v,v", [turns], dtype=tl.float32, is_pure=True, pack=1
    )
    c = tl.inline_asm_elementwise(
        "v_cos_f32 $0, $1", "=v,v", [turns], dtype=tl.float32, is_pure=True, pack=1
    )
    s = tl.inline_asm_elementwise(
        "v_sin_f32 $0, $1", "=v,v", [turns], dtype=tl.float32, is_pure=True, pack=1
    )

    x1_f = x1.to(tl.float32)
    x2_f = x2.to(tl.float32)
    o1 = (x1_f * c - x2_f * s).to(out_dtype)
    o2 = (x2_f * c + x1_f * s).to(out_dtype)

    if SINGLE_QKV_OUT:
        out_head_base = head_idx.to(tl.int64) * HEAD_DIM
        if MASK_HALF:
            tl.store(Q_OUT_PTR + out_head_base + offs_h, o1, mask=m_h)
            tl.store(Q_OUT_PTR + out_head_base + HALF_D + offs_h, o2, mask=m_h)
        else:
            tl.store(Q_OUT_PTR + out_head_base + offs_h, o1)
            tl.store(Q_OUT_PTR + out_head_base + HALF_D + offs_h, o2)
        if HAS_PASS:
            offs_p = tl.arange(0, BLOCK_PASS)
            if MASK_PASS:
                m_p = offs_p < PASS_DIM
                xp = tl.load(QKV_PTR + in_head_base + ROPE_DIM + offs_p, mask=m_p, other=0.0)
                if HAS_BIAS:
                    bp = tl.load(BIAS_PTR + bias_head_base + ROPE_DIM + offs_p, mask=m_p, other=0.0)
                    xp = (xp + bp).to(out_dtype)
                tl.store(Q_OUT_PTR + out_head_base + ROPE_DIM + offs_p, xp, mask=m_p)
            else:
                xp = tl.load(QKV_PTR + in_head_base + ROPE_DIM + offs_p)
                if HAS_BIAS:
                    bp = tl.load(BIAS_PTR + bias_head_base + ROPE_DIM + offs_p)
                    xp = (xp + bp).to(out_dtype)
                tl.store(Q_OUT_PTR + out_head_base + ROPE_DIM + offs_p, xp)
    else:
        if head_idx < h_q:
            q_base = t_idx.to(tl.int64) * (h_q * HEAD_DIM) + head_idx * HEAD_DIM
            if MASK_HALF:
                tl.store(Q_OUT_PTR + q_base + offs_h, o1, mask=m_h)
                tl.store(Q_OUT_PTR + q_base + HALF_D + offs_h, o2, mask=m_h)
            else:
                tl.store(Q_OUT_PTR + q_base + offs_h, o1)
                tl.store(Q_OUT_PTR + q_base + HALF_D + offs_h, o2)
            if HAS_PASS:
                offs_p = tl.arange(0, BLOCK_PASS)
                if MASK_PASS:
                    m_p = offs_p < PASS_DIM
                    xp = tl.load(QKV_PTR + in_head_base + ROPE_DIM + offs_p, mask=m_p, other=0.0)
                    if HAS_BIAS:
                        bp = tl.load(BIAS_PTR + bias_head_base + ROPE_DIM + offs_p, mask=m_p, other=0.0)
                        xp = (xp + bp).to(out_dtype)
                    tl.store(Q_OUT_PTR + q_base + ROPE_DIM + offs_p, xp, mask=m_p)
                else:
                    xp = tl.load(QKV_PTR + in_head_base + ROPE_DIM + offs_p)
                    if HAS_BIAS:
                        bp = tl.load(BIAS_PTR + bias_head_base + ROPE_DIM + offs_p)
                        xp = (xp + bp).to(out_dtype)
                    tl.store(Q_OUT_PTR + q_base + ROPE_DIM + offs_p, xp)
        else:
            k_head = head_idx - h_q
            k_base = t_idx.to(tl.int64) * ((h_qk - h_q) * HEAD_DIM) + k_head * HEAD_DIM
            if MASK_HALF:
                tl.store(K_OUT_PTR + k_base + offs_h, o1, mask=m_h)
                tl.store(K_OUT_PTR + k_base + HALF_D + offs_h, o2, mask=m_h)
            else:
                tl.store(K_OUT_PTR + k_base + offs_h, o1)
                tl.store(K_OUT_PTR + k_base + HALF_D + offs_h, o2)
            if HAS_PASS:
                offs_p = tl.arange(0, BLOCK_PASS)
                if MASK_PASS:
                    m_p = offs_p < PASS_DIM
                    xp = tl.load(QKV_PTR + in_head_base + ROPE_DIM + offs_p, mask=m_p, other=0.0)
                    if HAS_BIAS:
                        bp = tl.load(BIAS_PTR + bias_head_base + ROPE_DIM + offs_p, mask=m_p, other=0.0)
                        xp = (xp + bp).to(out_dtype)
                    tl.store(K_OUT_PTR + k_base + ROPE_DIM + offs_p, xp, mask=m_p)
                else:
                    xp = tl.load(QKV_PTR + in_head_base + ROPE_DIM + offs_p)
                    if HAS_BIAS:
                        bp = tl.load(BIAS_PTR + bias_head_base + ROPE_DIM + offs_p)
                        xp = (xp + bp).to(out_dtype)
                    tl.store(K_OUT_PTR + k_base + ROPE_DIM + offs_p, xp)


class Model(nn.Module):

    def __init__(self, num_heads: int, num_kv_heads: int, head_dim: int, rope_dim: int, rope_base: float=10000.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.rope_base = rope_base

        self.h_qk = num_heads + num_kv_heads
        self.h_all = num_heads + 2 * num_kv_heads
        self.qk_n = self.h_qk * head_dim
        self.total_dim = self.h_all * head_dim
        self.half_d = rope_dim // 2
        self.pass_dim = head_dim - rope_dim
        self.has_pass = self.pass_dim > 0

        self.BLOCK_HALF = triton.next_power_of_2(self.half_d)
        self.BLOCK_PASS = triton.next_power_of_2(self.pass_dim) if self.has_pass else 1
        self.BLOCK_HEAD = triton.next_power_of_2(head_dim)
        self.mask_half = self.BLOCK_HALF != self.half_d
        self.mask_pass = self.has_pass and (self.BLOCK_PASS != self.pass_dim)
        self.mask_head = self.BLOCK_HEAD != head_dim
        self.neg_log2_base_scale = -math.log2(float(rope_base)) * 2.0 / float(rope_dim)

        self._shape_qk_1 = (1, self.h_qk, head_dim)
        self._shape_qkv_1 = (1, self.h_all, head_dim)
        self._shape_v_1 = (1, num_kv_heads, head_dim)
        self._grid_qk_1 = ((self.h_qk + 1) // 2,)
        self._grid_qkv_1 = (self.h_all,)

    def forward(self, qkv: torch.Tensor, positions: torch.Tensor, qkv_bias: torch.Tensor | None=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if qkv_bias is None and qkv.numel() == self.total_dim and qkv.is_contiguous():
            pos_ptr = positions if positions.is_contiguous() else positions.contiguous()
            qk_out = torch.empty(self._shape_qk_1, device=qkv.device, dtype=qkv.dtype)
            _fused_qkv_rope_kernel[self._grid_qk_1](
                qkv,
                pos_ptr,
                qkv,
                qk_out,
                qk_out,
                qk_out,
                self.total_dim,
                self.num_heads,
                self.h_qk,
                self.h_all,
                HEAD_DIM=self.head_dim,
                HALF_D=self.half_d,
                ROPE_DIM=self.rope_dim,
                PASS_DIM=self.pass_dim,
                BLOCK_HALF=self.BLOCK_HALF,
                BLOCK_PASS=self.BLOCK_PASS,
                BLOCK_HEAD=self.BLOCK_HEAD,
                NEG_LOG2_BASE_SCALE=self.neg_log2_base_scale,
                IS_T1=True,
                HAS_BIAS=False,
                HAS_PASS=self.has_pass,
                MASK_HALF=self.mask_half,
                MASK_PASS=self.mask_pass,
                MASK_HEAD=self.mask_head,
                SINGLE_QK_OUT=True,
                SINGLE_QKV_OUT=False,
                num_warps=1,
            )
            return (
                qk_out[:, :self.num_heads],
                qk_out[:, self.num_heads:],
                qkv.view(-1)[self.qk_n:].view(self._shape_v_1),
            )

        qkv_c = qkv if qkv.is_contiguous() else qkv.contiguous()
        qkv_2d = qkv_c.view(-1, self.total_dim)
        T = qkv_2d.shape[0]
        pos_c = positions if positions.is_contiguous() else positions.contiguous()

        if qkv_bias is not None:
            bias_c = qkv_bias if qkv_bias.is_contiguous() else qkv_bias.contiguous()
            if T == 1:
                qkv_out = torch.empty(self._shape_qkv_1, device=qkv_c.device, dtype=qkv_c.dtype)
                _fused_qkv_rope_kernel[self._grid_qkv_1](
                    qkv_2d,
                    pos_c,
                    bias_c,
                    qkv_out,
                    qkv_out,
                    qkv_out,
                    self.total_dim,
                    self.num_heads,
                    self.h_qk,
                    self.h_all,
                    HEAD_DIM=self.head_dim,
                    HALF_D=self.half_d,
                    ROPE_DIM=self.rope_dim,
                    PASS_DIM=self.pass_dim,
                    BLOCK_HALF=self.BLOCK_HALF,
                    BLOCK_PASS=self.BLOCK_PASS,
                    BLOCK_HEAD=self.BLOCK_HEAD,
                    NEG_LOG2_BASE_SCALE=self.neg_log2_base_scale,
                    IS_T1=True,
                    HAS_BIAS=True,
                    HAS_PASS=self.has_pass,
                    MASK_HALF=self.mask_half,
                    MASK_PASS=self.mask_pass,
                    MASK_HEAD=self.mask_head,
                    SINGLE_QK_OUT=False,
                    SINGLE_QKV_OUT=True,
                    num_warps=1,
                )
                return (
                    qkv_out[:, :self.num_heads],
                    qkv_out[:, self.num_heads:self.h_qk],
                    qkv_out[:, self.h_qk:],
                )

            q_out = torch.empty((T, self.num_heads, self.head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
            k_out = torch.empty((T, self.num_kv_heads, self.head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
            v_out = torch.empty((T, self.num_kv_heads, self.head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
            _fused_qkv_rope_kernel[(T * self.h_all,)](
                qkv_2d,
                pos_c,
                bias_c,
                q_out,
                k_out,
                v_out,
                self.total_dim,
                self.num_heads,
                self.h_qk,
                self.h_all,
                HEAD_DIM=self.head_dim,
                HALF_D=self.half_d,
                ROPE_DIM=self.rope_dim,
                PASS_DIM=self.pass_dim,
                BLOCK_HALF=self.BLOCK_HALF,
                BLOCK_PASS=self.BLOCK_PASS,
                BLOCK_HEAD=self.BLOCK_HEAD,
                NEG_LOG2_BASE_SCALE=self.neg_log2_base_scale,
                IS_T1=False,
                HAS_BIAS=True,
                HAS_PASS=self.has_pass,
                MASK_HALF=self.mask_half,
                MASK_PASS=self.mask_pass,
                MASK_HEAD=self.mask_head,
                SINGLE_QK_OUT=False,
                SINGLE_QKV_OUT=False,
                num_warps=1,
            )
            return (q_out, k_out, v_out)

        q_out = torch.empty((T, self.num_heads, self.head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
        k_out = torch.empty((T, self.num_kv_heads, self.head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
        _fused_qkv_rope_kernel[(T * self.h_qk,)](
            qkv_2d,
            pos_c,
            qkv_2d,
            q_out,
            k_out,
            k_out,
            self.total_dim,
            self.num_heads,
            self.h_qk,
            self.h_all,
            HEAD_DIM=self.head_dim,
            HALF_D=self.half_d,
            ROPE_DIM=self.rope_dim,
            PASS_DIM=self.pass_dim,
            BLOCK_HALF=self.BLOCK_HALF,
            BLOCK_PASS=self.BLOCK_PASS,
            BLOCK_HEAD=self.BLOCK_HEAD,
            NEG_LOG2_BASE_SCALE=self.neg_log2_base_scale,
            IS_T1=False,
            HAS_BIAS=False,
            HAS_PASS=self.has_pass,
            MASK_HALF=self.mask_half,
            MASK_PASS=self.mask_pass,
            MASK_HEAD=self.mask_head,
            SINGLE_QK_OUT=False,
            SINGLE_QKV_OUT=False,
            num_warps=1,
        )
        v_out = qkv_2d[:, self.qk_n:].view(T, self.num_kv_heads, self.head_dim)
        return (q_out, k_out, v_out)

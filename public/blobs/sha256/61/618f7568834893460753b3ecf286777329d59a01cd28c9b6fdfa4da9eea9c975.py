import torch
import torch.nn as nn
import triton
import triton.language as tl

# Top-level tunable constants for campaign sweep
BLOCK_R_128 = 1
BLOCK_R_256 = 1
NW_128 = 1
NW_256 = 1
NUM_STAGES = 1


@triton.jit
def _moe_topk_gating_softmax_v5(
    x_ptr,
    w_ptr,
    i_ptr,
    N,
    stride_xn,
    stride_xe,
    NE: tl.constexpr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    BLOCK_R: tl.constexpr,
    EVEN_E: tl.constexpr,
    CONTIG_E: tl.constexpr,
):
    pid = tl.program_id(0)
    LOG2E: tl.constexpr = 1.4426950408889634
    NEG_INF: tl.constexpr = -float("inf")

    offs_e = tl.arange(0, BLOCK_E)
    if not EVEN_E:
        mask_e = offs_e < NE
    if CONTIG_E:
        e_offset = offs_e
    else:
        e_offset = offs_e.to(tl.int64) * stride_xe

    if BLOCK_R == 1:
        row = pid
        if row >= N:
            return
        row_x_ptr = x_ptr + row.to(tl.int64) * stride_xn + e_offset
        if EVEN_E:
            x = tl.load(row_x_ptr).to(tl.float32)
        else:
            x = tl.load(row_x_ptr, mask=mask_e, other=NEG_INF).to(tl.float32)

        row_out_off = row.to(tl.int64) * TOP_K
        row_w_ptr = w_ptr + row_out_off
        row_i_ptr = i_ptr + row_out_off

        if NUM_GROUPS > 0 and TOPK_GROUP > 0:
            row_max = tl.max(x, axis=0)
            neg_m_log2e = -row_max * LOG2E
            exps = tl.exp2(x * LOG2E + neg_m_log2e)
            if not EVEN_E:
                exps = tl.where(mask_e, exps, 0.0)
            inv_denom = 1.0 / tl.sum(exps, axis=0)

            group_size: tl.constexpr = NE // NUM_GROUPS
            group_ids = offs_e // group_size
            group_active = tl.zeros([BLOCK_E], dtype=tl.int1)
            xg = x
            for _g in tl.static_range(TOPK_GROUP):
                _, best_e_idx = tl.max(xg, axis=0, return_indices=True)
                best_g = best_e_idx // group_size
                if EVEN_E:
                    in_best_g = group_ids == best_g
                else:
                    in_best_g = (group_ids == best_g) & mask_e
                group_active = group_active | in_best_g
                xg = tl.where(in_best_g, NEG_INF, xg)
            work = tl.where(group_active, x, NEG_INF)
            for k in tl.static_range(TOP_K):
                val, idx = tl.max(work, axis=0, return_indices=True)
                work = tl.where(offs_e == idx, NEG_INF, work)
                w = tl.exp2(val * LOG2E + neg_m_log2e) * inv_denom
                tl.store(row_w_ptr + k, w)
                tl.store(row_i_ptr + k, idx.to(tl.int32))
        else:
            # Fuse row_max with k=0 top-1 argmax on raw logits x
            row_max, idx0 = tl.max(x, axis=0, return_indices=True)
            neg_m_log2e = -row_max * LOG2E
            exps = tl.exp2(x * LOG2E + neg_m_log2e)
            if not EVEN_E:
                exps = tl.where(mask_e, exps, 0.0)
            inv_denom = 1.0 / tl.sum(exps, axis=0)

            # For k=0, exp2(0) * inv_denom == inv_denom
            tl.store(row_w_ptr, inv_denom)
            tl.store(row_i_ptr, idx0.to(tl.int32))

            work = tl.where(offs_e == idx0, NEG_INF, x)
            for k in tl.static_range(1, TOP_K):
                val, idx = tl.max(work, axis=0, return_indices=True)
                work = tl.where(offs_e == idx, NEG_INF, work)
                w = tl.exp2(val * LOG2E + neg_m_log2e) * inv_denom
                tl.store(row_w_ptr + k, w)
                tl.store(row_i_ptr + k, idx.to(tl.int32))
    else:
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_r = rows < N
        ptrs = x_ptr + rows[:, None].to(tl.int64) * stride_xn + e_offset[None, :]
        if EVEN_E:
            mask = mask_r[:, None]
            x = tl.load(ptrs, mask=mask, other=NEG_INF).to(tl.float32)
        else:
            mask = mask_r[:, None] & mask_e[None, :]
            x = tl.load(ptrs, mask=mask, other=NEG_INF).to(tl.float32)

        row_out_off = rows.to(tl.int64) * TOP_K
        if NUM_GROUPS > 0 and TOPK_GROUP > 0:
            row_max = tl.max(x, axis=1)
            neg_m_log2e = -row_max * LOG2E
            exps = tl.exp2(x * LOG2E + neg_m_log2e[:, None])
            if not EVEN_E:
                exps = tl.where(mask, exps, 0.0)
            inv_denom = 1.0 / tl.sum(exps, axis=1)

            group_size: tl.constexpr = NE // NUM_GROUPS
            group_ids = offs_e[None, :] // group_size
            group_active = tl.zeros([BLOCK_R, BLOCK_E], dtype=tl.int1)
            xg = x
            for _g in tl.static_range(TOPK_GROUP):
                _, best_e_idx = tl.max(xg, axis=1, return_indices=True)
                best_g = (best_e_idx // group_size)[:, None]
                if EVEN_E:
                    in_best_g = group_ids == best_g
                else:
                    in_best_g = (group_ids == best_g) & mask_e[None, :]
                group_active = group_active | in_best_g
                xg = tl.where(in_best_g, NEG_INF, xg)
            work = tl.where(group_active, x, NEG_INF)
            for k in tl.static_range(TOP_K):
                val, idx = tl.max(work, axis=1, return_indices=True)
                work = tl.where(offs_e[None, :] == idx[:, None], NEG_INF, work)
                w = tl.exp2(val * LOG2E + neg_m_log2e) * inv_denom
                tl.store(w_ptr + row_out_off + k, w, mask=mask_r)
                tl.store(i_ptr + row_out_off + k, idx.to(tl.int32), mask=mask_r)
        else:
            row_max, idx0 = tl.max(x, axis=1, return_indices=True)
            neg_m_log2e = -row_max * LOG2E
            exps = tl.exp2(x * LOG2E + neg_m_log2e[:, None])
            if not EVEN_E:
                exps = tl.where(mask, exps, 0.0)
            inv_denom = 1.0 / tl.sum(exps, axis=1)

            tl.store(w_ptr + row_out_off, inv_denom, mask=mask_r)
            tl.store(i_ptr + row_out_off, idx0.to(tl.int32), mask=mask_r)

            work = tl.where(offs_e[None, :] == idx0[:, None], NEG_INF, x)
            for k in tl.static_range(1, TOP_K):
                val, idx = tl.max(work, axis=1, return_indices=True)
                work = tl.where(offs_e[None, :] == idx[:, None], NEG_INF, work)
                w = tl.exp2(val * LOG2E + neg_m_log2e) * inv_denom
                tl.store(w_ptr + row_out_off + k, w, mask=mask_r)
                tl.store(i_ptr + row_out_off + k, idx.to(tl.int32), mask=mask_r)


class Model(nn.Module):

    def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_expert_groups = num_expert_groups
        self.topk_group = topk_group
        self._ck_fast: dict = {}
        self._ck_cache: dict = {}

    def compile_launcher(
        self,
        gating_output: torch.Tensor,
        out_w: torch.Tensor,
        out_i: torch.Tensor,
        n: int,
        ne: int,
        sxn: int,
        sxe: int,
        contig_e: bool,
    ):
        block_e = triton.next_power_of_2(ne)
        even_e = block_e == ne
        if block_e <= 128:
            br = BLOCK_R_128
            nw = NW_128
        elif block_e <= 256:
            br = BLOCK_R_256
            nw = NW_256
        else:
            br = 1
            nw = 4

        grid_x = (n + br - 1) // br
        ck = _moe_topk_gating_softmax_v5.warmup(
            gating_output,
            out_w,
            out_i,
            n,
            sxn,
            sxe,
            NE=ne,
            BLOCK_E=block_e,
            TOP_K=self.top_k,
            NUM_GROUPS=self.num_expert_groups,
            TOPK_GROUP=self.topk_group,
            BLOCK_R=br,
            EVEN_E=even_e,
            CONTIG_E=contig_e,
            num_warps=nw,
            num_stages=NUM_STAGES,
            grid=(grid_x,),
        )
        entry = (
            ck.run,
            ck.function,
            ck.packed_metadata,
            br,
            ne,
            block_e,
            self.top_k,
            self.num_expert_groups,
            self.topk_group,
            even_e,
            contig_e,
        )
        if contig_e and gating_output.dtype == torch.float32:
            self._ck_fast[ne] = entry
        self._ck_cache[(gating_output.dtype, gating_output.device.index, ne, contig_e)] = entry
        return entry

    def forward(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        n, ne = gating_output.shape
        tk = self.top_k
        dev = gating_output.device
        out_w = torch.empty((n, tk), dtype=torch.float32, device=dev)
        out_i = torch.empty((n, tk), dtype=torch.int32, device=dev)
        if n == 0:
            return {"topk_weights": out_w, "topk_ids": out_i}

        sxn, sxe = gating_output.stride()
        if sxe == 1 and gating_output.dtype == torch.float32:
            entry = self._ck_fast.get(ne)
            if entry is None:
                entry = self.compile_launcher(gating_output, out_w, out_i, n, ne, sxn, 1, True)
        else:
            contig_e = sxe == 1
            key = (gating_output.dtype, dev.index, ne, contig_e)
            entry = self._ck_cache.get(key)
            if entry is None:
                entry = self.compile_launcher(gating_output, out_w, out_i, n, ne, sxn, sxe, contig_e)

        run, fn, meta, br, c_ne, c_be, c_tk, c_ng, c_tg, c_ee, c_ce = entry
        grid_x = (n + br - 1) // br
        stream = torch.cuda.current_stream().cuda_stream
        run(
            grid_x, 1, 1, stream, fn, meta, None, None, None,
            gating_output, out_w, out_i,
            n, sxn, sxe,
            c_ne, c_be, c_tk, c_ng, c_tg, br, c_ee, c_ce,
        )
        return {"topk_weights": out_w, "topk_ids": out_i}

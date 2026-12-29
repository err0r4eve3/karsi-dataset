import ctypes
import hashlib
import os
import subprocess
import tempfile
import torch
import torch.nn as nn

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

__device__ __forceinline__ void cmp_swap_desc(float& va, int& ia, float& vb, int& ib) {
    if (vb > va || (vb == va && ib < ia)) {
        float tv = va; va = vb; vb = tv;
        int ti = ia; ia = ib; ib = ti;
    }
}

__device__ __forceinline__ void sort4_desc(float v[4], int idx[4]) {
    cmp_swap_desc(v[0], idx[0], v[1], idx[1]);
    cmp_swap_desc(v[2], idx[2], v[3], idx[3]);
    cmp_swap_desc(v[0], idx[0], v[2], idx[2]);
    cmp_swap_desc(v[1], idx[1], v[3], idx[3]);
    cmp_swap_desc(v[1], idx[1], v[2], idx[2]);
}

__device__ __forceinline__ void warp_argmax(float& val, int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, val, offset);
        int oi = __shfl_xor_sync(0xffffffff, idx, offset);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

template <int WARPS_PER_BLOCK>
__global__ void moe_topk8_e128_kernel(
    const float* __restrict__ x,
    float* __restrict__ out_w,
    int32_t* __restrict__ out_id,
    int64_t n_rows
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t)blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (row >= n_rows) return;

    const float4* row_x4 = reinterpret_cast<const float4*>(x + row * 128);
    float4 d = row_x4[lane];

    float v[4] = {d.x, d.y, d.z, d.w};
    int idx[4] = {lane * 4 + 0, lane * 4 + 1, lane * 4 + 2, lane * 4 + 3};

    float m = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, offset));
    }
    if (m == -INFINITY) m = 0.0f;

    v[0] = expf(v[0] - m);
    v[1] = expf(v[1] - m);
    v[2] = expf(v[2] - m);
    v[3] = expf(v[3] - m);

    float s = (v[0] + v[1]) + (v[2] + v[3]);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        s += __shfl_xor_sync(0xffffffff, s, offset);
    }
    float inv_s = 1.0f / s;

    sort4_desc(v, idx);

    int cur = 0;
    float cur_v = v[0];
    int cur_i = idx[0];

    float my_w = 0.0f;
    int32_t my_id = 0;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = cur_v;
        int bi = cur_i;
        warp_argmax(bv, bi);
        if (lane == k) {
            my_w = bv * inv_s;
            my_id = (int32_t)bi;
        }
        if (cur_i == bi) {
            cur += 1;
            if (cur == 1) { cur_v = v[1]; cur_i = idx[1]; }
            else if (cur == 2) { cur_v = v[2]; cur_i = idx[2]; }
            else if (cur == 3) { cur_v = v[3]; cur_i = idx[3]; }
            else { cur_v = -INFINITY; cur_i = 0x7fffffff; }
        }
    }

    if (lane < 8) {
        out_w[row * 8 + lane] = my_w;
        out_id[row * 8 + lane] = my_id;
    }
}

template <int WARPS_PER_BLOCK>
__global__ void moe_topk8_e256_kernel(
    const float* __restrict__ x,
    float* __restrict__ out_w,
    int32_t* __restrict__ out_id,
    int64_t n_rows
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t)blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (row >= n_rows) return;

    const float4* row_x4 = reinterpret_cast<const float4*>(x + row * 256);
    float4 d0 = row_x4[lane];
    float4 d1 = row_x4[lane + 32];

    float va[4] = {d0.x, d0.y, d0.z, d0.w};
    int ia[4] = {lane * 4 + 0, lane * 4 + 1, lane * 4 + 2, lane * 4 + 3};

    float vb[4] = {d1.x, d1.y, d1.z, d1.w};
    int ib[4] = {128 + lane * 4 + 0, 128 + lane * 4 + 1, 128 + lane * 4 + 2, 128 + lane * 4 + 3};

    float ma = fmaxf(fmaxf(va[0], va[1]), fmaxf(va[2], va[3]));
    float mb = fmaxf(fmaxf(vb[0], vb[1]), fmaxf(vb[2], vb[3]));
    float m = fmaxf(ma, mb);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, offset));
    }
    if (m == -INFINITY) m = 0.0f;

    va[0] = expf(va[0] - m);
    va[1] = expf(va[1] - m);
    va[2] = expf(va[2] - m);
    va[3] = expf(va[3] - m);
    vb[0] = expf(vb[0] - m);
    vb[1] = expf(vb[1] - m);
    vb[2] = expf(vb[2] - m);
    vb[3] = expf(vb[3] - m);

    float s = ((va[0] + va[1]) + (va[2] + va[3])) + ((vb[0] + vb[1]) + (vb[2] + vb[3]));
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        s += __shfl_xor_sync(0xffffffff, s, offset);
    }
    float inv_s = 1.0f / s;

    sort4_desc(va, ia);
    sort4_desc(vb, ib);

    int ca = 0, cb = 0;
    float cva = va[0]; int cia = ia[0];
    float cvb = vb[0]; int cib = ib[0];

    float my_w = 0.0f;
    int32_t my_id = 0;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        bool pick_b = (cvb > cva) || (cvb == cva && cib < cia);
        float bv = pick_b ? cvb : cva;
        int bi = pick_b ? cib : cia;
        warp_argmax(bv, bi);
        if (lane == k) {
            my_w = bv * inv_s;
            my_id = (int32_t)bi;
        }
        if (cia == bi) {
            ca += 1;
            if (ca == 1) { cva = va[1]; cia = ia[1]; }
            else if (ca == 2) { cva = va[2]; cia = ia[2]; }
            else if (ca == 3) { cva = va[3]; cia = ia[3]; }
            else { cva = -INFINITY; cia = 0x7fffffff; }
        } else if (cib == bi) {
            cb += 1;
            if (cb == 1) { cvb = vb[1]; cib = ib[1]; }
            else if (cb == 2) { cvb = vb[2]; cib = ib[2]; }
            else if (cb == 3) { cvb = vb[3]; cib = ib[3]; }
            else { cvb = -INFINITY; cib = 0x7fffffff; }
        }
    }

    if (lane < 8) {
        out_w[row * 8 + lane] = my_w;
        out_id[row * 8 + lane] = my_id;
    }
}

extern "C" void launch_moe_topk8_e128(
    const float* x,
    float* out_w,
    int32_t* out_id,
    int64_t n_rows,
    uintptr_t stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (n_rows <= 64) {
        moe_topk8_e128_kernel<1><<<(int)n_rows, 32, 0, stream>>>(x, out_w, out_id, n_rows);
    } else {
        int blocks = (int)((n_rows + 3) / 4);
        moe_topk8_e128_kernel<4><<<blocks, 128, 0, stream>>>(x, out_w, out_id, n_rows);
    }
}

extern "C" void launch_moe_topk8_e256(
    const float* x,
    float* out_w,
    int32_t* out_id,
    int64_t n_rows,
    uintptr_t stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (n_rows <= 64) {
        moe_topk8_e256_kernel<1><<<(int)n_rows, 32, 0, stream>>>(x, out_w, out_id, n_rows);
    } else {
        int blocks = (int)((n_rows + 3) / 4);
        moe_topk8_e256_kernel<4><<<blocks, 128, 0, stream>>>(x, out_w, out_id, n_rows);
    }
}
"""

_LIB = None


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB

    h = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:16]
    cache_dir = os.path.join(tempfile.gettempdir(), "karsi_moe_topk_cuda")
    os.makedirs(cache_dir, exist_ok=True)
    so_path = os.path.join(cache_dir, f"moe_topk_{h}.so")
    if not os.path.exists(so_path):
        pid = os.getpid()
        cu_path = os.path.join(cache_dir, f"moe_topk_{h}_{pid}.cu")
        tmp_so = os.path.join(cache_dir, f"moe_topk_{h}_{pid}.so")
        with open(cu_path, "w", encoding="utf-8") as f:
            f.write(_CUDA_SRC)
        cap = torch.cuda.get_device_capability()
        arch = f"sm_{cap[0]}{cap[1]}"
        cmd = [
            "nvcc",
            "-O3",
            f"-arch={arch}",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            cu_path,
            "-o",
            tmp_so,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        os.replace(tmp_so, so_path)
        try:
            os.remove(cu_path)
        except OSError:
            pass

    lib = ctypes.CDLL(so_path)
    argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_uint64,
    ]
    lib.launch_moe_topk8_e128.argtypes = argtypes
    lib.launch_moe_topk8_e128.restype = None
    lib.launch_moe_topk8_e256.argtypes = argtypes
    lib.launch_moe_topk8_e256.restype = None
    _LIB = lib
    return _LIB


class Model(nn.Module):

    def __init__(self, top_k: int, num_expert_groups: int = 0, topk_group: int = 0) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_expert_groups = num_expert_groups
        self.topk_group = topk_group
        self._lib = _get_lib() if torch.cuda.is_available() else None

    def forward(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        if (
            self._lib is not None
            and gating_output.is_cuda
            and gating_output.ndim == 2
            and gating_output.dtype == torch.float32
            and self.num_expert_groups == 0
            and self.topk_group == 0
            and self.top_k == 8
        ):
            n_rows, num_experts = gating_output.shape
            if n_rows > 0 and (num_experts == 128 or num_experts == 256):
                x = gating_output if gating_output.is_contiguous() else gating_output.contiguous()
                if (x.data_ptr() & 15) == 0:
                    topk_weights = torch.empty((n_rows, 8), dtype=torch.float32, device=x.device)
                    topk_ids = torch.empty((n_rows, 8), dtype=torch.int32, device=x.device)
                    stream_ptr = torch.cuda.current_stream(x.device).cuda_stream
                    if num_experts == 128:
                        self._lib.launch_moe_topk8_e128(
                            x.data_ptr(),
                            topk_weights.data_ptr(),
                            topk_ids.data_ptr(),
                            n_rows,
                            stream_ptr,
                        )
                    else:
                        self._lib.launch_moe_topk8_e256(
                            x.data_ptr(),
                            topk_weights.data_ptr(),
                            topk_ids.data_ptr(),
                            n_rows,
                            stream_ptr,
                        )
                    return {"topk_weights": topk_weights, "topk_ids": topk_ids}

        return self._fallback(gating_output)

    def _fallback(self, gating_output: torch.Tensor) -> dict[str, torch.Tensor]:
        scores = torch.softmax(gating_output.float(), dim=-1)
        if self.num_expert_groups > 0 and self.topk_group > 0:
            n, ne = scores.shape
            group_size = ne // self.num_expert_groups
            grouped = scores.view(n, self.num_expert_groups, group_size)
            group_scores = grouped.amax(dim=-1)
            _, top_groups = torch.topk(group_scores, k=self.topk_group, dim=-1)
            mask = torch.zeros(n, self.num_expert_groups, dtype=torch.bool, device=scores.device)
            mask.scatter_(1, top_groups, True)
            mask = mask.unsqueeze(-1).expand(-1, -1, group_size).reshape(n, ne)
            scores = scores.masked_fill(~mask, 0.0)
        topk_weights, topk_ids = torch.topk(scores, k=self.top_k, dim=-1)
        return {"topk_weights": topk_weights, "topk_ids": topk_ids.to(torch.int32)}

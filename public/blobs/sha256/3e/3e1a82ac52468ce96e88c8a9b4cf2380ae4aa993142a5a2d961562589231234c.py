import hashlib
import importlib.util
import math
import os
import subprocess
import sysconfig
import tempfile
import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils import cpp_extension

_GET_RAW_STREAM = triton.runtime.driver.active.get_current_stream
_EMPTY = torch.empty

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

template <typename T>
__device__ __forceinline__ float to_float(T x);
template <>
__device__ __forceinline__ float to_float<__half>(__half x) { return __half2float(x); }
template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T from_float(float x);
template <>
__device__ __forceinline__ __half from_float<__half>(float x) { return __float2half_rn(x); }
template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

template <typename T, typename PosT>
__global__ void rope_t1_kernel(
    const T* __restrict__ qkv,
    const PosT* __restrict__ pos_ptr,
    T* __restrict__ out,
    int head_dim,
    int half_d,
    float neg_two_log2_base_over_d
) {
    int h = blockIdx.x;
    int tid = threadIdx.x;
    float pos = static_cast<float>(pos_ptr[0]);
    int base = h * head_dim;
    for (int i = tid; i < half_d; i += blockDim.x) {
        float inv_freq = exp2f(static_cast<float>(i) * neg_two_log2_base_over_d);
        float s, c;
        __sincosf(pos * inv_freq, &s, &c);
        float x1 = to_float(qkv[base + i]);
        float x2 = to_float(qkv[base + half_d + i]);
        out[base + i] = from_float<T>(x1 * c - x2 * s);
        out[base + half_d + i] = from_float<T>(x2 * c + x1 * s);
    }
}

extern "C" void launch_rope_t1(
    const void* qkv, const void* pos, void* out,
    int qk_heads, int head_dim, int half_d, float neg_c,
    int is_bf16, int is_int32, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int threads = half_d <= 32 ? 32 : (half_d <= 64 ? 64 : 128);
    if (is_bf16) {
        if (is_int32)
            rope_t1_kernel<__nv_bfloat16, int32_t><<<qk_heads, threads, 0, stream>>>(
                (const __nv_bfloat16*)qkv, (const int32_t*)pos, (__nv_bfloat16*)out, head_dim, half_d, neg_c);
        else
            rope_t1_kernel<__nv_bfloat16, int64_t><<<qk_heads, threads, 0, stream>>>(
                (const __nv_bfloat16*)qkv, (const int64_t*)pos, (__nv_bfloat16*)out, head_dim, half_d, neg_c);
    } else {
        if (is_int32)
            rope_t1_kernel<__half, int32_t><<<qk_heads, threads, 0, stream>>>(
                (const __half*)qkv, (const int32_t*)pos, (__half*)out, head_dim, half_d, neg_c);
        else
            rope_t1_kernel<__half, int64_t><<<qk_heads, threads, 0, stream>>>(
                (const __half*)qkv, (const int64_t*)pos, (__half*)out, head_dim, half_d, neg_c);
    }
}
"""

_CPP_SRC = r"""
#include <Python.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/csrc/autograd/python_variable.h>

extern "C" void launch_rope_t1(
    const void* qkv, const void* pos, void* out,
    int qk_heads, int head_dim, int half_d, float neg_c,
    int is_bf16, int is_int32, void* stream_ptr);

static PyObject* py_fused_rope_t1(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 7) {
        PyErr_SetString(PyExc_TypeError, "expected 7 args");
        return nullptr;
    }
    if (!THPVariable_Check(args[0]) || !THPVariable_Check(args[1])) {
        Py_RETURN_NONE;
    }
    const at::Tensor& qkv = THPVariable_Unpack(args[0]);
    const at::Tensor& pos = THPVariable_Unpack(args[1]);
    int64_t num_heads = PyLong_AsLongLong(args[2]);
    int64_t num_kv_heads = PyLong_AsLongLong(args[3]);
    int64_t head_dim = PyLong_AsLongLong(args[4]);
    int64_t rope_dim = PyLong_AsLongLong(args[5]);
    float neg_c = static_cast<float>(PyFloat_AsDouble(args[6]));

    int64_t n = num_heads * head_dim;
    int64_t kv_n = num_kv_heads * head_dim;
    int64_t k_end = n + kv_n;
    int64_t qkv_dim = k_end + kv_n;

    auto st = qkv.scalar_type();
    auto pt = pos.scalar_type();
    if (
        rope_dim != head_dim
        || !qkv.is_cuda()
        || !pos.is_cuda()
        || qkv.dim() != 2
        || qkv.size(0) != 1
        || qkv.size(1) != qkv_dim
        || pos.dim() != 1
        || pos.size(0) != 1
        || !qkv.is_contiguous()
        || !pos.is_contiguous()
        || (st != at::kBFloat16 && st != at::kHalf)
        || (pt != at::kInt && pt != at::kLong)
    ) {
        Py_RETURN_NONE;
    }

    int qk_heads = static_cast<int>(num_heads + num_kv_heads);
    at::Tensor buf = at::empty({k_end}, qkv.options());
    void* stream = at::cuda::getCurrentCUDAStream(qkv.device().index()).stream();
    launch_rope_t1(
        qkv.data_ptr(), pos.data_ptr(), buf.data_ptr(),
        qk_heads, static_cast<int>(head_dim), static_cast<int>(rope_dim >> 1), neg_c,
        st == at::kBFloat16 ? 1 : 0,
        pt == at::kInt ? 1 : 0,
        stream
    );

    at::Tensor q = buf.as_strided({1, num_heads, head_dim}, {n, head_dim, 1}, 0);
    at::Tensor k = buf.as_strided({1, num_kv_heads, head_dim}, {kv_n, head_dim, 1}, n);
    at::Tensor v = qkv.as_strided({1, num_kv_heads, head_dim}, {qkv_dim, head_dim, 1}, k_end);

    PyObject* out = PyTuple_New(3);
    PyTuple_SET_ITEM(out, 0, THPVariable_Wrap(std::move(q)));
    PyTuple_SET_ITEM(out, 1, THPVariable_Wrap(std::move(k)));
    PyTuple_SET_ITEM(out, 2, THPVariable_Wrap(std::move(v)));
    return out;
}

static PyMethodDef Methods[] = {
    {"fused_rope_t1", (PyCFunction)py_fused_rope_t1, METH_FASTCALL, ""},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "karsi_fast_rope_ext", nullptr, -1, Methods
};

PyMODINIT_FUNC PyInit_karsi_fast_rope_ext(void) {
    return PyModule_Create(&moduledef);
}
"""

_EXT_MOD = None


def _get_ext():
    global _EXT_MOD
    if _EXT_MOD is not None:
        return _EXT_MOD
    try:
        h = hashlib.sha256((_CUDA_SRC + _CPP_SRC).encode("utf-8")).hexdigest()[:16]
        cache_dir = os.path.join(tempfile.gettempdir(), "karsi_rope_ext_cache")
        os.makedirs(cache_dir, exist_ok=True)
        so_path = os.path.join(cache_dir, f"karsi_fast_rope_ext_{h}.so")
        if not os.path.exists(so_path):
            pid = os.getpid()
            cu_path = os.path.join(cache_dir, f"k_{h}_{pid}.cu")
            obj_path = os.path.join(cache_dir, f"k_{h}_{pid}.o")
            cpp_path = os.path.join(cache_dir, f"w_{h}_{pid}.cpp")
            tmp_so = os.path.join(cache_dir, f"tmp_{h}_{pid}.so")
            with open(cu_path, "w") as f:
                f.write(_CUDA_SRC)
            with open(cpp_path, "w") as f:
                f.write(_CPP_SRC)
            major, minor = torch.cuda.get_device_capability()
            arch = f"compute_{major}{minor}"
            code = f"sm_{major}{minor}"
            r1 = subprocess.run(
                [
                    "nvcc", "-O3", "--use_fast_math", "-Xcompiler", "-fPIC",
                    "-gencode", f"arch={arch},code={code}",
                    "-c", cu_path, "-o", obj_path,
                ],
                capture_output=True,
                text=True,
            )
            if r1.returncode != 0:
                _EXT_MOD = False
                return False
            inc_flags = [f"-I{p}" for p in cpp_extension.include_paths(device_type="cuda")]
            inc_flags.append(f"-I{sysconfig.get_path('include')}")
            lib_flags = [f"-L{p}" for p in cpp_extension.library_paths(device_type="cuda")]
            r2 = subprocess.run(
                [
                    "g++", "-O3", "-shared", "-fPIC", "-std=c++20",
                    *inc_flags, cpp_path, obj_path,
                    *lib_flags, "-L/usr/local/cuda/lib64",
                    "-lc10", "-lc10_cuda", "-ltorch_cpu", "-ltorch_cuda", "-ltorch_python", "-lcudart",
                    "-o", tmp_so,
                ],
                capture_output=True,
                text=True,
            )
            if r2.returncode != 0:
                _EXT_MOD = False
                return False
            os.replace(tmp_so, so_path)
            for p in (cu_path, obj_path, cpp_path):
                try:
                    os.remove(p)
                except OSError:
                    pass
        spec = importlib.util.spec_from_file_location("karsi_fast_rope_ext", so_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT_MOD = mod.fused_rope_t1
        return _EXT_MOD
    except Exception:
        _EXT_MOD = False
        return False


@triton.jit
def _fused_qkv_rope_general_kernel(
    qkv_ptr,
    pos_ptr,
    bias_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    stride_qkv_t,
    stride_qkv_d,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    num_heads,
    num_kv_heads,
    q_dim,
    k_end,
    head_dim: tl.constexpr,
    half_rope: tl.constexpr,
    rope_dim: tl.constexpr,
    BLOCK_HEAD: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
    BLOCK_PASS: tl.constexpr,
    NEG_TWO_LOG2_BASE_OVER_D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    WRITE_V: tl.constexpr,
    HAS_PASS: tl.constexpr,
):
    pid = tl.program_id(0)
    total_h = num_heads + num_kv_heads + (num_kv_heads if WRITE_V else 0)
    t = pid // total_h
    h_idx = pid - t * total_h

    t64 = t.to(tl.int64)
    row_base = t64 * stride_qkv_t

    is_q = h_idx < num_heads
    is_qk = h_idx < (num_heads + num_kv_heads)

    if WRITE_V and (not is_qk):
        vh = h_idx - num_heads - num_kv_heads
        in_col = k_end + vh * head_dim
        offs_d = tl.arange(0, BLOCK_HEAD)
        mask_d = offs_d < head_dim
        v_val = tl.load(
            qkv_ptr + row_base + (in_col + offs_d) * stride_qkv_d,
            mask=mask_d,
            other=0.0,
        )
        if HAS_BIAS:
            v_bias = tl.load(bias_ptr + in_col + offs_d, mask=mask_d, other=0.0)
            v_val = v_val + v_bias
        out_base = t64 * stride_vt + vh.to(tl.int64) * stride_vh
        tl.store(v_ptr + out_base + offs_d, v_val, mask=mask_d)
    else:
        offs_half = tl.arange(0, BLOCK_HALF)
        mask_half = offs_half < half_rope

        pos = tl.load(pos_ptr + t64).to(tl.float32)
        inv_freq = tl.exp2(offs_half.to(tl.float32) * NEG_TWO_LOG2_BASE_OVER_D)
        freqs = pos * inv_freq
        cos = tl.cos(freqs)
        sin = tl.sin(freqs)

        if is_q:
            in_col = h_idx * head_dim
            out_ptr = q_ptr
            out_base = t64 * stride_qt + h_idx.to(tl.int64) * stride_qh
        else:
            kh = h_idx - num_heads
            in_col = q_dim + kh * head_dim
            out_ptr = k_ptr
            out_base = t64 * stride_kt + kh.to(tl.int64) * stride_kh

        col1 = in_col + offs_half
        col2 = col1 + half_rope

        x1 = tl.load(qkv_ptr + row_base + col1 * stride_qkv_d, mask=mask_half, other=0.0)
        x2 = tl.load(qkv_ptr + row_base + col2 * stride_qkv_d, mask=mask_half, other=0.0)
        if HAS_BIAS:
            b1 = tl.load(bias_ptr + col1, mask=mask_half, other=0.0)
            b2 = tl.load(bias_ptr + col2, mask=mask_half, other=0.0)
            x1 = x1 + b1
            x2 = x2 + b2

        x1_f = x1.to(tl.float32)
        x2_f = x2.to(tl.float32)
        o1 = (x1_f * cos - x2_f * sin).to(x1.dtype)
        o2 = (x2_f * cos + x1_f * sin).to(x2.dtype)

        tl.store(out_ptr + out_base + offs_half, o1, mask=mask_half)
        tl.store(out_ptr + out_base + half_rope + offs_half, o2, mask=mask_half)

        if HAS_PASS:
            offs_p = tl.arange(0, BLOCK_PASS)
            pass_dim = head_dim - rope_dim
            mask_p = offs_p < pass_dim
            col_p = in_col + rope_dim + offs_p
            xp = tl.load(qkv_ptr + row_base + col_p * stride_qkv_d, mask=mask_p, other=0.0)
            if HAS_BIAS:
                bp = tl.load(bias_ptr + col_p, mask=mask_p, other=0.0)
                xp = xp + bp
            tl.store(out_ptr + out_base + rope_dim + offs_p, xp, mask=mask_p)


class Model(nn.Module):

    def __init__(self, num_heads: int, num_kv_heads: int, head_dim: int, rope_dim: int, rope_base: float = 10000.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.rope_dim = rope_dim
        self.rope_base = rope_base
        self._neg_two_log2_base_over_d = -2.0 * math.log2(float(rope_base)) / float(rope_dim)
        self._half_rope = rope_dim // 2
        self._block_head = triton.next_power_of_2(head_dim)
        self._block_half = triton.next_power_of_2(self._half_rope)
        self._has_pass = rope_dim < head_dim
        self._block_pass = triton.next_power_of_2(max(1, head_dim - rope_dim)) if self._has_pass else 1
        n = num_heads * head_dim
        kv_n = num_kv_heads * head_dim
        k_end = n + kv_n
        self._n = n
        self._kv_n = kv_n
        self._k_end = k_end
        self._qk_heads = num_heads + num_kv_heads
        self._ext_fn = _get_ext()

    def forward(self, qkv: torch.Tensor, positions: torch.Tensor, qkv_bias: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if qkv_bias is None:
            fn = self._ext_fn
            if fn:
                res = fn(
                    qkv,
                    positions,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    self.rope_dim,
                    self._neg_two_log2_base_over_d,
                )
                if res is not None:
                    return res

        qkv_2d = qkv.reshape(-1, qkv.shape[-1])
        pos_1d = positions.reshape(-1).contiguous()
        t = qkv_2d.shape[0]
        n = self._n
        kv_n = self._kv_n
        k_end = self._k_end
        has_bias = qkv_bias is not None

        if (not has_bias) and t == 1 and qkv_2d.is_contiguous():
            write_v = False
            buf = _EMPTY((t * k_end,), dtype=qkv.dtype, device=qkv.device)
            q = buf[:t * n].view(t, self.num_heads, self.head_dim)
            k = buf[t * n:].view(t, self.num_kv_heads, self.head_dim)
            v = qkv_2d[:, k_end:k_end + kv_n].view(1, self.num_kv_heads, self.head_dim)
            total_h = self._qk_heads
        else:
            write_v = True
            buf = _EMPTY((t * (n + 2 * kv_n),), dtype=qkv.dtype, device=qkv.device)
            q = buf[:t * n].view(t, self.num_heads, self.head_dim)
            k = buf[t * n:t * k_end].view(t, self.num_kv_heads, self.head_dim)
            v = buf[t * k_end:].view(t, self.num_kv_heads, self.head_dim)
            total_h = self.num_heads + 2 * self.num_kv_heads

        bias_arg = qkv_bias.contiguous() if has_bias else qkv_2d
        grid = (t * total_h,)
        _fused_qkv_rope_general_kernel[grid](
            qkv_2d,
            pos_1d,
            bias_arg,
            q,
            k,
            v,
            qkv_2d.stride(0),
            qkv_2d.stride(1),
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            self.num_heads,
            self.num_kv_heads,
            n,
            k_end,
            head_dim=self.head_dim,
            half_rope=self._half_rope,
            rope_dim=self.rope_dim,
            BLOCK_HEAD=self._block_head,
            BLOCK_HALF=self._block_half,
            BLOCK_PASS=self._block_pass,
            NEG_TWO_LOG2_BASE_OVER_D=self._neg_two_log2_base_over_d,
            HAS_BIAS=has_bias,
            WRITE_V=write_v,
            HAS_PASS=self._has_pass,
            num_warps=2,
        )
        return (q, k, v)

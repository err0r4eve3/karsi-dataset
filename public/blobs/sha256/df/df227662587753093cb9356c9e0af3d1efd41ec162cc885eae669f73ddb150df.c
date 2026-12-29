#include <arm_neon.h>
#include <stddef.h>

void kernel_run(const float *restrict a, const float *restrict b, float *restrict out, size_t n) {
    const float32x4_t c_a = vdupq_n_f32(1.5f);
    const float32x4_t c_b = vdupq_n_f32(0.75f);
    size_t i = 0;

    for (; i + 16 <= n; i += 16) {
        float32x4_t a0 = vld1q_f32(a + i);
        float32x4_t b0 = vld1q_f32(b + i);
        float32x4_t a1 = vld1q_f32(a + i + 4);
        float32x4_t b1 = vld1q_f32(b + i + 4);
        float32x4_t a2 = vld1q_f32(a + i + 8);
        float32x4_t b2 = vld1q_f32(b + i + 8);
        float32x4_t a3 = vld1q_f32(a + i + 12);
        float32x4_t b3 = vld1q_f32(b + i + 12);

        float32x4_t o0 = vfmaq_f32(vmulq_f32(b0, c_b), a0, c_a);
        float32x4_t o1 = vfmaq_f32(vmulq_f32(b1, c_b), a1, c_a);
        float32x4_t o2 = vfmaq_f32(vmulq_f32(b2, c_b), a2, c_a);
        float32x4_t o3 = vfmaq_f32(vmulq_f32(b3, c_b), a3, c_a);

        vst1q_f32(out + i, o0);
        vst1q_f32(out + i + 4, o1);
        vst1q_f32(out + i + 8, o2);
        vst1q_f32(out + i + 12, o3);
    }

    for (; i + 4 <= n; i += 4) {
        float32x4_t av = vld1q_f32(a + i);
        float32x4_t bv = vld1q_f32(b + i);
        vst1q_f32(out + i, vfmaq_f32(vmulq_f32(bv, c_b), av, c_a));
    }

    for (; i < n; i++) {
        out[i] = a[i] * 1.5f + b[i] * 0.75f;
    }
}

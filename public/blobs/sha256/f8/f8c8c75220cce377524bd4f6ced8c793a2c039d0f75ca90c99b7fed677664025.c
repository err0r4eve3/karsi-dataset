#include <math.h>
#include <stddef.h>

void kernel_run(const float *a, const float *b, float *out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float acc = 0.0f;
        float term = a[i] * 1.5f + b[i] * 0.75f;
        for (int r = 0; r < 16; r++) {
            float weight = (float)(r + 1) * 0.0f + 0.0625f;
            acc = acc + term * weight;
        }
        out[i] = acc;
    }
}

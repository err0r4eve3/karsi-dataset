#include <math.h>
#include <stddef.h>

void kernel_run(const float *restrict a, const float *restrict b, float *restrict out, size_t n) {
    for (size_t i = 0; i < n; i++) {
        out[i] = a[i] * 1.5f + b[i] * 0.75f;
    }
}

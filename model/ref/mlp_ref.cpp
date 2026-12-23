// Bit-exact C++ reference of the int8 MNIST MLP. See mlp_ref.h.

#include "mlp_ref.h"
#include "mlp_weights.h"

static_assert(MLP_IN == REF_IN && MLP_H1 == REF_H1 && MLP_H2 == REF_H2 && MLP_OUT == REF_OUT,
              "mlp_weights.h sizes differ from mlp_ref.h: re-export or update REF_* sizes");

// Requantize constants are scalars (per-tensor) or one per neuron (per-channel).
#if MLP_PER_CHANNEL
#define RQ(arr, n) (arr[n])
#else
#define RQ(val, n) (val)
#endif

void fc_layer(const uint8_t *x, const int8_t *W, const int32_t *b,
              int n_in, int n_out, int32_t *acc) {
    for (int n = 0; n < n_out; n++) {
        int32_t sum = b[n];
        const int8_t *row = W + n * n_in;
        for (int k = 0; k < n_in; k++)
            sum += (int32_t)x[k] * (int32_t)row[k];
        acc[n] = sum;
    }
}

uint8_t requant(int32_t acc, int32_t m, int32_t shift) {
    // >> on a negative int64 is an arithmetic shift (rounds toward -inf), as in
    // PyTorch. Negative results are clamped to 0 anyway, which is the ReLU.
    int64_t y = ((int64_t)acc * m + ((int64_t)1 << (shift - 1))) >> shift;
    if (y < 0) return 0;
    if (y > 255) return 255;
    return (uint8_t)y;
}

int argmax(const int32_t *v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (v[i] > v[best]) best = i;
    return best;
}

int mlp_forward(const uint8_t *image, MlpTrace *trace) {
    MlpTrace local;
    MlpTrace &t = trace ? *trace : local;

    fc_layer(image, &W1[0][0], B1, MLP_IN, MLP_H1, t.acc1);
    for (int n = 0; n < MLP_H1; n++)
        t.x1[n] = requant(t.acc1[n], RQ(M1, n), RQ(SHIFT1, n));

    fc_layer(t.x1, &W2[0][0], B2, MLP_H1, MLP_H2, t.acc2);
    for (int n = 0; n < MLP_H2; n++)
        t.x2[n] = requant(t.acc2[n], RQ(M2, n), RQ(SHIFT2, n));

    fc_layer(t.x2, &W3[0][0], B3, MLP_H2, MLP_OUT, t.logits);
    return argmax(t.logits, MLP_OUT);
}

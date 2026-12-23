// Step 4 of the roadmap: bit-exact C++ reference of the int8 MNIST MLP.
//
// Plain C++ with no HLS types, so it runs anywhere: on the PC, as the reference
// inside the HLS testbench (step 5), and on the ARM cores as the CPU-only
// baseline (step 9). Its integer math must match quantize_mlp.forward_int()
// in Python exactly; test_mlp_ref.cpp checks that.

#ifndef MLP_REF_H
#define MLP_REF_H

#include <stdint.h>

// Sizes, repeated here so callers don't need the large weights header.
#define REF_IN  784
#define REF_H1  128
#define REF_H2  64
#define REF_OUT 10

// One fully connected layer: acc[n] = sum_k x[k] * W[n][k] + b[n].
// W is row-major [n_out][n_in]. uint8 inputs times int8 weights, int32 accumulator.
void fc_layer(const uint8_t *x, const int8_t *W, const int32_t *b,
              int n_in, int n_out, int32_t *acc);

// Requantize one accumulator to uint8:
//   clamp((acc * m + 2^(shift-1)) >> shift, 0, 255)
// The clamp at 0 is the ReLU. acc * m needs 64 bits.
uint8_t requant(int32_t acc, int32_t m, int32_t shift);

// Index of the largest value; the first one wins a tie (same as torch.argmax).
int argmax(const int32_t *v, int n);

// Every intermediate result of one image, for layer-by-layer checks.
struct MlpTrace {
    int32_t acc1[REF_H1];
    uint8_t x1[REF_H1];
    int32_t acc2[REF_H2];
    uint8_t x2[REF_H2];
    int32_t logits[REF_OUT];
};

// Run the whole network on one 28x28 image (784 raw pixels, 0..255).
// Returns the predicted digit. Fills *trace if it is not null.
int mlp_forward(const uint8_t *image, MlpTrace *trace);

#endif // MLP_REF_H

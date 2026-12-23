// Step 5 of the roadmap: int8 MNIST MLP as one HLS kernel.
//
// Same integer math as the C++ reference (model/ref/mlp_ref.cpp), so results
// must match it bit for bit:
//   FC1: 784 -> 128, requantize + ReLU to uint8
//   FC2: 128 -> 64,  requantize + ReLU to uint8
//   FC3: 64  -> 10,  int32 scores, digit = argmax
//
// Differences from matmul.cpp, and why:
//   - One image at a time is a matrix-vector multiply, so there is no B matrix,
//     no transpose and no C tiles: each weight is used once per image.
//   - All 109 KB of weights live on-chip as ROMs (from mlp_weights.h), so only
//     the 784-byte image comes from DDR and only 10 scores + 1 digit go back.
//   - PAR weights of one row are read together (ARRAY_RESHAPE packs them into
//     one wide ROM word), giving PAR multiply-accumulates per clock cycle.

#include <stdint.h>
#include "ap_int.h"
#include "mlp_weights.h"

// Multiply-accumulates per cycle in each layer. Must divide 784, 128 and 64,
// so 16 is the largest choice. Step 9 can add parallelism across outputs.
#define PAR 16

// Largest batch the testbench sends in cosim; only sizes the m_axi model.
#define MAX_BATCH 10

static_assert(MLP_IN % PAR == 0 && MLP_H1 % PAR == 0 && MLP_H2 % PAR == 0,
              "PAR must divide every layer's input size");

// acc[n] = B[n] + sum_k x[k] * W[n][k]
// The k loop is split into chunks of PAR; each pipelined iteration does one
// chunk (PAR products added in a tree, then one add into acc).
template <int IN, int OUT>
static void fc_layer(const uint8_t x[IN], const int8_t W[OUT][IN],
                     const int32_t B[OUT], int32_t acc[OUT]) {
    #pragma HLS INLINE off
ROWS:
    for (int n = 0; n < OUT; n++) {
        int32_t sum = B[n];
    CHUNKS:
        for (int c = 0; c < IN / PAR; c++) {
            #pragma HLS PIPELINE II=1
            int32_t part = 0;
        LANES:
            for (int p = 0; p < PAR; p++) {
                #pragma HLS UNROLL
                int k = c * PAR + p;
                // uint8 x int8 fits in 17 bits signed
                part += (ap_int<17>)((ap_uint<8>)x[k]) * (ap_int<8>)W[n][k];
            }
            sum += part;
        }
        acc[n] = sum;
    }
}

// clamp((acc * m + 2^(shift-1)) >> shift, 0, 255). The clamp at 0 is the ReLU.
// The accumulator needs at most 21 bits here and m has 15, so 48 bits is plenty.
static uint8_t requant(int32_t acc, int32_t m, int32_t shift) {
    #pragma HLS INLINE
    ap_int<48> y = ((ap_int<48>)acc * m + ((ap_int<48>)1 << (shift - 1))) >> shift;
    if (y < 0) return 0;
    if (y > 255) return 255;
    return (uint8_t)y;
}

template <int N>
static void requant_layer(const int32_t acc[N], uint8_t out[N], int layer) {
    #pragma HLS INLINE off
    for (int n = 0; n < N; n++) {
        #pragma HLS PIPELINE II=1
#if MLP_PER_CHANNEL
        out[n] = layer == 1 ? requant(acc[n], M1[n], SHIFT1[n]) : requant(acc[n], M2[n], SHIFT2[n]);
#else
        out[n] = layer == 1 ? requant(acc[n], M1, SHIFT1) : requant(acc[n], M2, SHIFT2);
#endif
    }
}

// One image: DDR -> x0 -> FC1 -> FC2 -> FC3 -> scores and digit.
static void mlp_one(const uint8_t *image, int32_t *scores, uint8_t *digit) {
    #pragma HLS INLINE off
    uint8_t x0[MLP_IN], x1[MLP_H1], x2[MLP_H2];
    int32_t acc1[MLP_H1], acc2[MLP_H2], logits[MLP_OUT];
    #pragma HLS ARRAY_PARTITION variable=x0 cyclic factor=PAR dim=1
    #pragma HLS ARRAY_PARTITION variable=x1 cyclic factor=PAR dim=1
    #pragma HLS ARRAY_PARTITION variable=x2 cyclic factor=PAR dim=1

LOAD:
    for (int k = 0; k < MLP_IN; k++) {
        #pragma HLS PIPELINE II=1
        x0[k] = image[k];
    }

    fc_layer<MLP_IN, MLP_H1>(x0, W1, B1, acc1);
    requant_layer<MLP_H1>(acc1, x1, 1);
    fc_layer<MLP_H1, MLP_H2>(x1, W2, B2, acc2);
    requant_layer<MLP_H2>(acc2, x2, 2);
    fc_layer<MLP_H2, MLP_OUT>(x2, W3, B3, logits);

    // argmax; strict > keeps the first maximum, same as the reference.
    // The best score so far is kept in a register (best_val) rather than
    // re-read as logits[best], which kept this loop from meeting timing.
    int best = 0;
    int32_t best_val = logits[0];
STORE:
    for (int i = 0; i < MLP_OUT; i++) {
        #pragma HLS PIPELINE II=1
        int32_t v = logits[i];
        scores[i] = v;
        if (v > best_val) {
            best_val = v;
            best = i;
        }
    }
    *digit = (uint8_t)best;
}

/* Top-level function: HLS synthesis entry point.
 *
 * Ports:
 *   images    n_images x 784 raw pixels (uint8), read over m_axi
 *   scores    n_images x 10 int32 class scores, written over m_axi
 *   digits    n_images predicted digits, written over m_axi
 *   n_images  number of images, set by the ARM over AXI-Lite
 *
 * The weights are not ports: they are ROMs inside the kernel.
 */
void mlp(const uint8_t *images, int32_t *scores, uint8_t *digits, int n_images) {
    #pragma HLS INTERFACE m_axi port=images bundle=gmem0 offset=slave depth=MAX_BATCH*MLP_IN \
        max_read_burst_length=64
    #pragma HLS INTERFACE m_axi port=scores bundle=gmem1 offset=slave depth=MAX_BATCH*MLP_OUT
    #pragma HLS INTERFACE m_axi port=digits bundle=gmem1 offset=slave depth=MAX_BATCH
    #pragma HLS INTERFACE s_axilite port=n_images
    #pragma HLS INTERFACE s_axilite port=return

    // Pack PAR consecutive weights of a row into one ROM word, so a single
    // read returns a whole chunk. W3 has only 10 rows, so its ROM stays small.
    #pragma HLS ARRAY_RESHAPE variable=W1 cyclic factor=PAR dim=2
    #pragma HLS ARRAY_RESHAPE variable=W2 cyclic factor=PAR dim=2
    #pragma HLS ARRAY_RESHAPE variable=W3 cyclic factor=PAR dim=2

IMAGES:
    for (int i = 0; i < n_images; i++) {
        #pragma HLS LOOP_TRIPCOUNT min=1 max=MAX_BATCH
        mlp_one(images + i * MLP_IN, scores + i * MLP_OUT, digits + i);
    }
}

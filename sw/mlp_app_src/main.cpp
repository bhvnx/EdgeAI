// Step 8 of the roadmap: bare-metal app on the Zybo Z7-20 ARM core that runs
// the MNIST MLP on the FPGA kernel and checks it.
//
// What it does, printed over the USB-UART (115200 baud):
//   1. Runs the 10 test images on the ARM with the C++ reference (mlp_ref.cpp)
//      and checks them against mlp_testvec.h. This is also the CPU-only baseline.
//   2. Runs the same 10 images on the FPGA kernel and checks the scores and
//      digits bit for bit against mlp_testvec.h.
//   3. Times both: one image at a time, and a batch of 10 per kernel start.
//
// Memory and caches: the kernel reads and writes DDR through the HP0 port,
// which is not cache-coherent with the ARM. So the app flushes the image
// buffer before starting the kernel (the kernel must see the data in DDR,
// not in the ARM's cache) and invalidates the result buffers afterwards
// (the ARM must re-read DDR, not stale cached copies).

#include <cstdio>
#include <cstring>

#include "xil_cache.h"
#include "xil_io.h"
#include "xil_printf.h"
#include "xmlp.h"
#include "xparameters.h"
#include "xiltimer.h"   // XTime_GetTime, COUNTS_PER_SECOND (ARM global timer)

#include "mlp_ref.h"
#include "mlp_testvec.h"

#ifndef XPAR_MLP_0_BASEADDR
#define XPAR_MLP_0_BASEADDR 0x40000000   // from vivado/out/address_map.txt
#endif

#define CACHE_LINE 32
#define N MLP_N_TEST

// DDR buffers shared with the kernel. Cache-line aligned and padded so that a
// flush or invalidate never touches a neighbouring variable.
#define ROUND_UP(x) ((((x) + CACHE_LINE - 1) / CACHE_LINE) * CACHE_LINE)
static uint8_t images[ROUND_UP(N * REF_IN)] __attribute__((aligned(CACHE_LINE)));
static int32_t scores[ROUND_UP(N * REF_OUT * 4) / 4] __attribute__((aligned(CACHE_LINE)));
static uint8_t digits[ROUND_UP(N)] __attribute__((aligned(CACHE_LINE)));

static XMlp mlp;

static uint32_t to_us(XTime t) { return (uint32_t)((t * 1000000ULL) / COUNTS_PER_SECOND); }

// The ARM global timer that XTime_GetTime reads (0xF8F00200, counting at CPU/2)
// is normally started by the FSBL. When the app is loaded over JTAG after a
// system reset there is no FSBL, so the timer stays off and every time reads 0.
// Start it here if it isn't running (control register bit 0 = enable).
#define GTIMER_CTRL (0xF8F00200 + 0x08)
static bool start_global_timer() {
    if (!(Xil_In32(GTIMER_CTRL) & 1)) Xil_Out32(GTIMER_CTRL, 1);
    XTime a, b;
    XTime_GetTime(&a);
    for (volatile int i = 0; i < 1000; i++) {}
    XTime_GetTime(&b);
    return b > a;
}

// Start the kernel on `count` images starting at image `first`, wait for done.
// Returns the time from start to done.
static XTime run_kernel(int first, int count) {
    Xil_DCacheFlushRange((UINTPTR)images, sizeof(images));
    Xil_DCacheInvalidateRange((UINTPTR)scores, sizeof(scores));
    Xil_DCacheInvalidateRange((UINTPTR)digits, sizeof(digits));

    XMlp_Set_images(&mlp, (u64)(UINTPTR)&images[first * REF_IN]);
    XMlp_Set_scores(&mlp, (u64)(UINTPTR)&scores[first * REF_OUT]);
    XMlp_Set_digits(&mlp, (u64)(UINTPTR)&digits[first]);
    XMlp_Set_n_images(&mlp, count);

    XTime t0, t1;
    XTime_GetTime(&t0);
    XMlp_Start(&mlp);
    while (!XMlp_IsDone(&mlp)) {}
    XTime_GetTime(&t1);

    Xil_DCacheInvalidateRange((UINTPTR)scores, sizeof(scores));
    Xil_DCacheInvalidateRange((UINTPTR)digits, sizeof(digits));
    return t1 - t0;
}

// Compare kernel results with the expected values. Returns the number of bad images.
static int check_kernel_results() {
    int bad_images = 0;
    for (int i = 0; i < N; i++) {
        int bad = digits[i] != TEST_PRED[i];
        for (int j = 0; j < REF_OUT; j++)
            bad += scores[i * REF_OUT + j] != TEST_LOGITS[i][j];
        printf("  image %d (label %d): FPGA says %d, expected %d  %s\n",
               i, TEST_LABEL[i], digits[i], TEST_PRED[i], bad ? "MISMATCH" : "ok");
        bad_images += bad != 0;
    }
    return bad_images;
}

int main() {
    printf("\r\n=== MNIST int8 MLP on Zybo Z7-20 ===\r\n");
    if (!start_global_timer())
        printf("WARNING: global timer is not counting; timings below will read 0\r\n");

#ifdef SDT
    int st = XMlp_Initialize(&mlp, XPAR_MLP_0_BASEADDR);
#else
    int st = XMlp_Initialize(&mlp, XPAR_MLP_0_DEVICE_ID);
#endif
    if (st != XST_SUCCESS) {
        printf("XMlp_Initialize failed (%d)\r\n", st);
        return 1;
    }

    for (int i = 0; i < N; i++)
        memcpy(&images[i * REF_IN], TEST_X[i], REF_IN);

    // ---- 1. ARM reference (CPU-only baseline) ----------------------------
    printf("\r\n1. ARM Cortex-A9, C++ reference\r\n");
    int arm_bad = 0;
    XTime t0, t1;
    XTime_GetTime(&t0);
    for (int i = 0; i < N; i++) {
        MlpTrace t;
        int d = mlp_forward(TEST_X[i], &t);
        int bad = d != TEST_PRED[i];
        for (int j = 0; j < REF_OUT; j++) bad += t.logits[j] != TEST_LOGITS[i][j];
        arm_bad += bad != 0;
    }
    XTime_GetTime(&t1);
    uint32_t arm_us = to_us(t1 - t0) / N;
    printf("  %d of %d images match, %lu us per image\r\n", N - arm_bad, N, (unsigned long)arm_us);

    // ---- 2. FPGA kernel, batch of 10, correctness -------------------------
    printf("\r\n2. FPGA kernel, all %d images in one start\r\n", N);
    memset(scores, 0, sizeof(scores));
    memset(digits, 0xFF, sizeof(digits));
    XTime batch = run_kernel(0, N);
    int fpga_bad = check_kernel_results();

    // ---- 3. Timing ------------------------------------------------------
    // One image per start: includes the register writes and the start/done handshake.
    XTime single = 0;
    for (int i = 0; i < N; i++) single += run_kernel(i, 1);
    int fpga_bad_single = check_kernel_results() ;

    uint32_t fpga_single_us = to_us(single) / N;
    uint32_t fpga_batch_us = to_us(batch) / N;
    printf("\r\n3. Timing (ARM at 667 MHz, FPGA kernel at 100 MHz)\r\n");
    printf("  ARM reference:           %5lu us per image\r\n", (unsigned long)arm_us);
    printf("  FPGA, 1 image per start: %5lu us per image\r\n", (unsigned long)fpga_single_us);
    printf("  FPGA, batch of %d:       %5lu us per image\r\n", N, (unsigned long)fpga_batch_us);
    if (fpga_batch_us)
        printf("  speedup over ARM (batch): %lu.%lux\r\n",
               (unsigned long)(arm_us / fpga_batch_us),
               (unsigned long)((arm_us * 10 / fpga_batch_us) % 10));

    int failed = arm_bad + fpga_bad + fpga_bad_single;
    printf(failed ? "\r\nFAIL: %d mismatch(es)\r\n" : "\r\nPASS: ARM and FPGA match the integer model bit for bit\r\n",
           failed);
    return failed ? 1 : 0;
}

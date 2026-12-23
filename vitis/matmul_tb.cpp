// matmul_tb.cpp
#include <cstdio>
#include <cstdlib>
#include <cmath>

// Declaration matching your top-level function in matmul.cpp
void matmul(float *A, float *B, float *B_T, float *C, int N);



#define MAX_N 512

int main(int argc, char **argv) {
    // N can be passed as argv[1] (default 32). Must be a multiple of
    // FETCH_TILE (16) and <= MAX_N, otherwise the kernel has no edge handling.
    int N = 32;
    if (argc > 1) N = atoi(argv[1]);
    if (N < 16 || N > MAX_N || (N % 16) != 0) {
        printf("Invalid N=%d: must be a multiple of 16 in [16, %d]\n", N, MAX_N);
        return 1;
    }
    printf("Running with N=%d\n", N);

    static float A[MAX_N*MAX_N], B[MAX_N*MAX_N], B_T[MAX_N*MAX_N],
                 C[MAX_N*MAX_N], C_ref[MAX_N*MAX_N];
    // A = identity matrix
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            A[i*N+j] = (i == j) ? 1.0f : 0.0f;

    // B = known pattern
    for (int i = 0; i < N*N; i++)
        B[i] = (float)(i % 7) + 1.0f;

    // Software reference: identity * B = B
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++)
                sum += A[i*N+k] * B[k*N+j];
            C_ref[i*N+j] = sum;
        }

    // Call the HLS kernel under test
    matmul(A, B, B_T, C, N);

    // Compare
    int errors = 0;
    for (int i = 0; i < N*N; i++) {
        float diff = fabsf(C[i] - C_ref[i]);
        if (diff > 1e-3f) {
            printf("MISMATCH at [%d]: got %f expected %f\n", i, C[i], C_ref[i]);
            errors++;
        }
    }

    printf(errors == 0 ? "TEST PASSED\n" : "TEST FAILED (%d errors)\n", errors);
    return errors;   // non-zero return = simulation marked as FAILED in HLS
}

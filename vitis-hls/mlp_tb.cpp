// Testbench for the int8 MLP kernel (mlp.cpp).
//
// 1. Runs the 10 test vectors from mlp_testvec.h through the kernel and checks
//    the scores and digits against the Python integer model. This part also
//    runs in cosim.
// 2. If a folder with the raw MNIST test files is passed as argv[1] (csim only;
//    "none" skips it),
//    runs all 10,000 test images and checks every one against the C++
//    reference (model/ref/mlp_ref.cpp), bit for bit.
//
// Returns 0 only if everything matches, so csim/cosim report PASS or FAIL.

#include <cstdio>
#include <string>
#include <vector>

#include "mlp_ref.h"
#include "mlp_testvec.h"

void mlp(const uint8_t *images, int32_t *scores, uint8_t *digits, int n_images);

static int check_test_vectors() {
    static uint8_t images[MLP_N_TEST * REF_IN];
    static int32_t scores[MLP_N_TEST * REF_OUT];
    static uint8_t digits[MLP_N_TEST];
    for (int i = 0; i < MLP_N_TEST; i++)
        for (int k = 0; k < REF_IN; k++)
            images[i * REF_IN + k] = TEST_X[i][k];

    mlp(images, scores, digits, MLP_N_TEST);

    int failed = 0;
    printf("Test vectors (%d images)\n", MLP_N_TEST);
    for (int i = 0; i < MLP_N_TEST; i++) {
        int bad = 0;
        for (int j = 0; j < REF_OUT; j++) {
            if (scores[i * REF_OUT + j] != TEST_LOGITS[i][j]) {
                if (!bad) printf("  image %d score[%d]: got %d, expected %d\n",
                                 i, j, scores[i * REF_OUT + j], TEST_LOGITS[i][j]);
                bad++;
            }
        }
        if (digits[i] != TEST_PRED[i]) bad++;
        printf("  image %d (label %d): kernel says %d, expected %d  %s\n",
               i, TEST_LABEL[i], digits[i], TEST_PRED[i], bad ? "MISMATCH" : "ok");
        if (bad) failed++;
    }
    return failed;
}

static bool read_idx(const std::string &path, int magic_want, size_t item, std::vector<uint8_t> &data, int &count) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t h[16];
    int header = item > 1 ? 16 : 8;
    bool ok = fread(h, 1, header, f) == (size_t)header;
    int magic = (h[0] << 24) | (h[1] << 16) | (h[2] << 8) | h[3];
    count = (h[4] << 24) | (h[5] << 16) | (h[6] << 8) | h[7];
    if (ok && magic == magic_want) {
        data.resize((size_t)count * item);
        ok = fread(data.data(), 1, data.size(), f) == data.size();
    } else {
        ok = false;
    }
    fclose(f);
    return ok;
}

// Returns the number of images where the kernel and the reference disagree.
static int check_full_test_set(const std::string &dir) {
    std::vector<uint8_t> images, labels;
    int n = 0, n_lab = 0;
    if (!read_idx(dir + "/t10k-images-idx3-ubyte", 2051, REF_IN, images, n) ||
        !read_idx(dir + "/t10k-labels-idx1-ubyte", 2049, 1, labels, n_lab) || n != n_lab) {
        printf("\nFull test set: cannot read MNIST files in %s, skipped\n", dir.c_str());
        return 0;
    }
    std::vector<int32_t> scores((size_t)n * REF_OUT);
    std::vector<uint8_t> digits(n);
    mlp(images.data(), scores.data(), digits.data(), n);

    int mismatches = 0, correct = 0;
    for (int i = 0; i < n; i++) {
        MlpTrace t;
        int want = mlp_forward(&images[(size_t)i * REF_IN], &t);
        bool same = digits[i] == want;
        for (int j = 0; j < REF_OUT; j++) same &= scores[(size_t)i * REF_OUT + j] == t.logits[j];
        if (!same && mismatches++ < 5)
            printf("  image %d: kernel %d, reference %d\n", i, digits[i], want);
        correct += digits[i] == labels[i];
    }
    printf("\nFull test set (%d images): accuracy %.2f%% (%d/%d), %d differ from the C++ reference\n",
           n, 100.0 * correct / n, correct, n, mismatches);
    return mismatches;
}

int main(int argc, char **argv) {
    int failed = check_test_vectors();
    if (argc > 1 && std::string(argv[1]) != "none") failed += check_full_test_set(argv[1]);
    printf(failed ? "FAIL\n" : "PASS: kernel matches the integer model bit for bit\n");
    return failed ? 1 : 0;
}

// Checks the C++ reference against the Python integer model, layer by layer,
// then runs the full MNIST test set and times it.
//
// Build and run from the repo root:
//   g++ -std=c++17 -O2 -Wall -Wextra -I model/headers -I model/ref model/ref/mlp_ref.cpp model/ref/test_mlp_ref.cpp -o model/ref/test_mlp_ref.exe
//   model/ref/test_mlp_ref.exe                       # uses model/data/MNIST/raw
//   model/ref/test_mlp_ref.exe path/to/MNIST/raw     # or another folder
//
// Exit code 0 only if every layer of every test vector matches exactly.

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "mlp_ref.h"
#include "mlp_testvec.h"

// Compare n values; print the first mismatch. Returns the number of mismatches.
template <typename A, typename B>
static int compare(const char *what, int img, const A *got, const B *want, int n) {
    int bad = 0;
    for (int i = 0; i < n; i++) {
        if ((long long)got[i] != (long long)want[i]) {
            if (bad == 0)
                printf("  image %d %s[%d]: got %lld, expected %lld\n",
                       img, what, i, (long long)got[i], (long long)want[i]);
            bad++;
        }
    }
    if (bad > 1) printf("  image %d %s: %d of %d values differ\n", img, what, bad, n);
    return bad;
}

static int check_test_vectors() {
    printf("Layer-by-layer check against mlp_testvec.h (%d images)\n", MLP_N_TEST);
    int failed_images = 0;
    for (int i = 0; i < MLP_N_TEST; i++) {
        MlpTrace t;
        int pred = mlp_forward(TEST_X[i], &t);
        int bad = 0;
        bad += compare("acc1", i, t.acc1, TEST_ACC1[i], REF_H1);
        bad += compare("x1", i, t.x1, TEST_X1[i], REF_H1);
        bad += compare("acc2", i, t.acc2, TEST_ACC2[i], REF_H2);
        bad += compare("x2", i, t.x2, TEST_X2[i], REF_H2);
        bad += compare("logits", i, t.logits, TEST_LOGITS[i], REF_OUT);
        if (pred != TEST_PRED[i]) {
            printf("  image %d: predicted %d, expected %d\n", i, pred, TEST_PRED[i]);
            bad++;
        }
        printf("  image %d (MNIST #%d, label %d): predicted %d  %s\n",
               i, TEST_INDEX[i], TEST_LABEL[i], pred, bad ? "MISMATCH" : "ok");
        if (bad) failed_images++;
    }
    return failed_images;
}

// MNIST idx files: big-endian header, then raw bytes.
static bool read_idx(const std::string &path, int expect_magic, std::vector<uint8_t> &data, int &count) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    uint8_t h[16];
    int header = (expect_magic == 2051) ? 16 : 8;
    bool ok = fread(h, 1, header, f) == (size_t)header;
    int magic = (h[0] << 24) | (h[1] << 16) | (h[2] << 8) | h[3];
    count = (h[4] << 24) | (h[5] << 16) | (h[6] << 8) | h[7];
    if (ok && magic == expect_magic) {
        size_t n = (size_t)count * (expect_magic == 2051 ? REF_IN : 1);
        data.resize(n);
        ok = fread(data.data(), 1, n, f) == n;
    } else {
        ok = false;
    }
    fclose(f);
    return ok;
}

static void run_full_test_set(const std::string &dir) {
    std::vector<uint8_t> images, labels;
    int n_img = 0, n_lab = 0;
    if (!read_idx(dir + "/t10k-images-idx3-ubyte", 2051, images, n_img) ||
        !read_idx(dir + "/t10k-labels-idx1-ubyte", 2049, labels, n_lab) || n_img != n_lab) {
        printf("\nSkipping full test set: could not read MNIST files in %s\n", dir.c_str());
        return;
    }
    printf("\nFull MNIST test set (%d images)\n", n_img);
    int correct = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_img; i++)
        correct += mlp_forward(&images[(size_t)i * REF_IN], nullptr) == labels[i];
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    printf("  accuracy %.2f%% (%d/%d)\n", 100.0 * correct / n_img, correct, n_img);
    printf("  %.1f us per image on this PC (one core, -O2)\n", us / n_img);
}

int main(int argc, char **argv) {
    int failed = check_test_vectors();
    printf(failed ? "FAIL: %d image(s) differ from the Python model\n"
                  : "PASS: every layer matches the Python model bit for bit\n", failed);
    run_full_test_set(argc > 1 ? argv[1] : "model/data/MNIST/raw");
    return failed ? 1 : 0;
}

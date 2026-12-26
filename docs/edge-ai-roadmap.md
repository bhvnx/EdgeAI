# Run an MNIST MLP on the Zynq-7020

Ten steps from a PyTorch MLP to int8 inference on the board. Train and quantize the MLP on the PC, turn its fully connected layers into an HLS kernel, then have the ARM cores feed the FPGA fabric through DDR.

> **You are here:** step 9. The MLP runs on the Zybo Z7-20 and matches the integer model bit for bit (all 10 test images, run 2 ways). Next, rerun with the timer fix to get real timings, then optimize.

## How the data flows

```
 PC (steps 1-4)     Zynq XC7Z020
 ┌──────────────┐   ┌───────────────────────────────────────────────┐
 │ PyTorch      │   │  PS (step 8)               PL (steps 5-7)     │
 │ train +      │   │  ┌───────────────┐ AXI-Lite┌───────────────┐  │
 │ quantize     │   │  │ ARM A9 x2     │────────▶│ HLS kernel    │  │
 └──────┬───────┘   │  └───────────────┘         │ int8 MACs     │  │
        │           │  ┌───────────────┐ HP/ACP  │ FC layers     │  │
        │           │  │ DDR ctrl      │◀────────│ ReLU, requant │  │
        │           │  └───────┬───────┘         │ argmax        │  │
        │           │          │                 └───────────────┘  │
        │           └──────────┼────────────────────────────────────┘
        │  weights +      ┌────┴─────┐
        └──test vectors──▶│   DDR    │
           (step 3)       └──────────┘
```

## The MLP at a glance

A suggested starting size. Each layer is one matrix-vector multiply, `y = W·x + b`, followed by ReLU (except the last).

| Layer | Shape (out × in) | Weights | MACs per image |
|---|---|---|---|
| FC1 + ReLU | 128 × 784 | 100,352 | 100,352 |
| FC2 + ReLU | 64 × 128 | 8,192 | 8,192 |
| FC3 → argmax | 10 × 64 | 640 | 640 |
| **Total** | | **109,184** (about 107 KB at int8) | **109,184** |

What this means for the hardware:
- **All the weights fit on-chip.** 107 KB is well under the 7020's ~630 KB of BRAM, so you can load them once and keep them there. Only the 784-byte input image and the 10 scores need to cross DDR.
- **FC1 is about 92% of the work.** Optimize it first.
- **Sizes almost fit your tiling.** 784, 128 and 64 are multiples of 16, so they work with your `FETCH_TILE`. 10 is not: pad FC3 to 16 outputs with zero weights and ignore the extra 6.

---

## Model (steps 1–4): on your PC, in Python and plain C++

### 1. Train the MLP and get a baseline
A small MLP keeps every later step quick to iterate on, and it fits on the chip without streaming weights.
- [x] Train a 784-128-64-10 MLP with ReLU on MNIST in PyTorch (flatten the 28×28 image to 784)
- [x] Record the float test accuracy (expect roughly 97–98%)
- [x] Confirm the weight count and MACs match the table above

**Done when:** you have a float accuracy number to compare everything against.

**Result:** 97.65% float test accuracy after 10 epochs ([model/train_mlp.py](../model/train_mlp.py), saved to `model/out/mlp_fp32.pt` and `baseline.json`). FC1 does 91.9% of the MACs.

### 2. Quantize to int8
Float math is costly on the 7020. The fabric is good at int8 multiplies with int32 accumulators. MLPs usually quantize with little accuracy loss.
- [x] Quantize the input pixels to 8 bits (0–255, or scaled to int8)
- [x] Try post-training quantization of weights and activations first
- [x] Switch to quantization-aware training (Brevitas) if accuracy drops too much (not needed)
- [x] Write down each layer's scale (and zero point, if you use one)

**Done when:** int8 accuracy is within about 1% of float.

**Result:** 97.64% int8 test accuracy, 0.01 points below float, with per-tensor scales ([model/quantize_mlp.py](../model/quantize_mlp.py), saved to `model/out/mlp_int8.pt` and `quant_report.json`). The integer scheme the hardware must match:
- Input is the raw uint8 pixel. Weights are int8 (−127..127, no zero point). FC1 and FC2 outputs are uint8 (0..255).
- Each FC layer: int32 accumulator = Σ x·W + bias.
- After FC1 and FC2: `y = clamp((acc · m + 2^(shift−1)) >> shift, 0, 255)`. The clamp at 0 is the ReLU. FC1 uses m = 19583, shift = 25; FC2 uses m = 28031, shift = 23.
- FC3: argmax of the raw int32 accumulators, no requantize.
- Accumulator ranges on the test set: FC1 needs 21 bits, FC2 and FC3 need 18. A 32-bit accumulator is safe; `ap_int<24>` would also be enough.

### 3. Export the weights and expected results
These files connect Python to the hardware, and they are the answer key for every test.
- [x] Dump W1/b1, W2/b2, W3/b3 and the scales to C headers (`int8_t` weights, `int32_t` biases)
- [x] Save about 10 test images and their labels
- [x] Save the output of FC1, FC2 and FC3 for those images

**Done when:** one script regenerates all the exported files from the trained model.

**Result:** [model/export_headers.py](../model/export_headers.py) writes two headers to `model/headers/`:
- `mlp_weights.h`: layer sizes, `W1..W3` (int8), `B1..B3` (int32), `M1/SHIFT1`, `M2/SHIFT2`.
- `mlp_testvec.h`: 10 test images (one per digit), labels, and every layer's expected output (`TEST_ACC1`, `TEST_X1`, `TEST_ACC2`, `TEST_X2`, `TEST_LOGITS`, `TEST_PRED`).

FC3 is exported unpadded (10 rows). If the kernel pads it to 16, take the argmax over the first 10 outputs only.

Rerun all three scripts in order after retraining: `train_mlp.py` → `quantize_mlp.py` → `export_headers.py`.

### 4. Write a bit-exact C++ reference
A plain C++ version using the same integer math. It is the reference your HLS testbench checks against, and your CPU-only speed baseline.
- [x] Write one `fc_layer()` function: int8 × int8 → int32 accumulate, add bias
- [x] Add requantize (int32 → int8) and ReLU after FC1 and FC2
- [x] Add argmax after FC3
- [x] Compare each layer against the Python outputs

**Done when:** every layer matches Python bit for bit, and the predicted digits match.

**Result:** [model/ref/mlp_ref.cpp](../model/ref/mlp_ref.cpp) with its test [model/ref/test_mlp_ref.cpp](../model/ref/test_mlp_ref.cpp). Every layer of all 10 test vectors matches exactly, and the full 10,000-image test set gives 97.64% (9764/10000), the same as Python. It takes about 50–70 µs per image on one PC core. Build and run from the repo root:
```
g++ -std=c++17 -O2 -Wall -Wextra -I model/headers -I model/ref model/ref/mlp_ref.cpp model/ref/test_mlp_ref.cpp -o model/ref/test_mlp_ref.exe
model/ref/test_mlp_ref.exe
```

---

## Hardware (steps 5–7): in Vitis HLS and Vivado

### 5. Turn the FC layer into an HLS kernel
Every MLP layer is the same operation, so you need one good kernel, not several. For one image at a time it's a matrix-vector multiply. Your matmul does the same math with an N×N matrix in place of a single vector.
- [x] Float tiled matmul passes csim and cosim
- [x] Generalize the matmul to non-square shapes (out × in, such as 128 × 784)
- [x] Switch to int8 inputs and weights with an int32 accumulator
- [x] Simplify it to a matrix-vector multiply (one image) and drop the transpose step if it's no longer needed
- [x] Add bias, requantize and ReLU after the accumulator
- [x] Chain FC1 → FC2 → FC3 → argmax in one top function
- [x] Store all weights in on-chip BRAM; partition the arrays so several MACs can read in parallel

**Done when:** the full MLP kernel passes csim against the C++ reference.

**Result:** [vitis-hls/mlp.cpp](../vitis-hls/mlp.cpp) (top function `mlp`) with testbench [vitis-hls/mlp_tb.cpp](../vitis-hls/mlp_tb.cpp), in its own HLS component [vitis-hls/mlp_component/](../vitis-hls/mlp_component/). `matmul.cpp` and `hls_component` are unchanged.
- One templated `fc_layer<IN, OUT>` serves all three layers. It does `PAR = 16` multiply-accumulates per cycle, reading 16 weights at once from a ROM word packed by `ARRAY_RESHAPE`.
- Ports: `images` in (m_axi), `scores` and `digits` out (m_axi), `n_images` (AXI-Lite). The weights are ROMs inside the kernel.
- csim: the 10 test vectors match, and all 10,000 MNIST test images match the C++ reference bit for bit (97.64%). The full-set csim takes several minutes because it's a debug build.

### 6. Verify and size in HLS
The same loop you already use: csim, csynth, cosim, then read the reports.
- [x] csim on all saved test images
- [x] csynth: check latency, II and resource use
- [x] cosim on one or two images
- [x] Compare resources against the [chip budget](#chip-budget-xc7z020), especially BRAM for the weights

**Done when:** the whole MLP passes cosim and fits on the chip.

**Result:** cosim passes on the 10 test vectors (Verilog, 78,903 cycles for 10 images).

| | Per image | Notes |
|---|---|---|
| Latency | 7,890 cycles ≈ 79 µs at 100 MHz | FC1 is 6,284 of them; every loop runs at II=1 |
| Estimated Fmax | 137 MHz | after keeping argmax's best score in a register |
| BRAM_18K | 77 of 280 (27%) | HLS counts 18K halves; FC1's weights use 65 |
| DSP48 | 28 of 220 (12%) | HLS estimate; most int8 multiplies are built from LUTs |
| LUT / FF | 8.2k (15%) / 4.9k (4%) | HLS estimate; Vivado's real numbers are in step 7 |

There's plenty of room left for step 9: 87% of the DSPs are unused, and FC1 could do more MACs per cycle by also unrolling across output neurons.

### 7. Build the hardware in Vivado
Package the kernel as IP and connect it to the ARM cores and DDR.
- [x] Give the top function an `s_axilite` control port and `m_axi` ports for the image and result
- [x] Export the HLS IP
- [x] Block design: Zynq PS7, your IP, HP/ACP ports enabled
- [x] Meet timing, generate the bitstream, export the `.xsa`

**Done when:** the bitstream builds with no timing violations.

**Result:** board Digilent Zybo Z7-20 (board files `zybo-z7-20:1.2` from the Vivado Store). [vivado/build_mlp_zybo.tcl](../vivado/build_mlp_zybo.tcl) builds everything from scratch:
```
cd vitis-hls/mlp_component
vitis-run --mode hls --package --config hls_config.cfg --work_dir mlp_component
cd ../..
vivado -mode batch -source vivado/build_mlp_zybo.tcl
```
- Block design: PS7 with the Zybo preset, FCLK_CLK0 = 100 MHz. Control goes through M_AXI_GP0 → `s_axi_control`. Both data ports `m_axi_gmem0` and `m_axi_gmem1` go → S_AXI_HP0 → DDR. The kernel's `interrupt` goes → IRQ_F2P.
- Kernel registers at **0x4000_0000**. The kernel sees all of DDR (0x0000_0000, 1 GB) through HP0. HP0 is not cache-coherent, so the app must flush and invalidate caches (step 8).
- Timing met: WNS +0.950 ns (setup), WHS +0.017 ns (hold) at 100 MHz.
- Whole design, post-route: 4.5k LUTs (8.5%), 5.3k FFs (5%), 36 of 140 BRAM tiles (26%), 51 of 220 DSPs (23%).
- Output in `vivado/out/`: `mlp_zybo.xsa` (with bitstream), `timing_summary.rpt`, `utilization.rpt`, `address_map.txt`.
- The critical warnings about negative `DQS_TO_CLK_DELAY` come from Digilent's Zybo Z7 preset (measured board trace delays). They're expected and harmless.

---

## System (steps 8–10): on the board

### 8. Write the software on the ARM cores
The ARM cores (PS) send an image, start the kernel and read the predicted digit.
- [x] Choose a bare-metal Vitis app or Linux with PYNQ
- [x] Copy one 784-byte test image into DDR (the weights are already inside the kernel)
- [x] Start the kernel through its control registers and wait for done
- [x] Flush and invalidate the cache around DDR buffers
- [x] Compare the predicted digit and scores with the reference outputs

**Done when:** the board classifies a test digit correctly.

**Result (board run, 2026-12-26):** PASS. On the Zybo Z7-20, all 10 test images give the expected digit and exactly the expected scores, both as one batch of 10 and as one image per kernel start. The ARM reference matches too. So the cache flush/invalidate and the HP0 path to DDR work.

The timings in that run all read 0 µs: the ARM global timer was never started, because the JTAG flow skips the FSBL that normally starts it. The app now starts the timer itself (`start_global_timer()` in `main.cpp`) and warns if it still isn't counting. It's rebuilt but not yet rerun on the board.
- [sw/mlp_app_src/main.cpp](../sw/mlp_app_src/main.cpp) does three things:
  - runs the 10 test images on the ARM with the C++ reference (the CPU baseline)
  - runs them on the FPGA kernel, all 10 in one start and then one per start
  - checks every score and digit against `mlp_testvec.h` and prints the timings and speedup
- The app uses the HLS-generated `XMlp` driver (`XMlp_Initialize` with base address 0x4000_0000). It flushes the image buffer before each start and invalidates the result buffers after done.
- Build: `vitis.bat -s sw/build_mlp_app.py` creates the standalone platform (`ps7_cortexa9_0`) from `vivado/out/mlp_zybo.xsa` and the app in `sw/ws/`, compiled at `-O2`. Output: `sw/ws/mlp_app/build/mlp_app.elf`.
- Run: set JP5 to JTAG, connect USB, open a serial terminal at 115200 baud, then `xsdb sw/run_on_board.tcl`.
- Timing uses `XTime_GetTime` from `xiltimer.h`. In this Vitis version it replaces the old `xtime_l.h`. On the Cortex-A9 it only reads the global timer (0xF8F00200, counting at CPU/2); it doesn't start it.

### 9. Measure and optimize ⬅ you are here
The numbers show whether the FPGA is worth it and where to work next.
- [ ] Measure latency per image and images per second
- [ ] Run the C++ reference on the ARM cores as a baseline
- [ ] Run all 10,000 MNIST test images on the board and check accuracy
- [ ] Optimize FC1 first: more MACs in parallel (unroll + array partition), II=1 on the inner loop
- [ ] Try batching several images, or pipelining the layers with dataflow, for throughput

**Done when:** you can state the speedup over ARM-only, along with the accuracy.

For scale: 109k MACs with 64 MACs running per cycle at 100 MHz is about 17 µs of pure compute per image. Real latency will be higher, but it gives you a target.

### 10. Scale up
Once the MLP runs end to end, move to convolutions.
- [ ] Try a LeNet-style CNN on MNIST: add convolution (im2col + your matmul, or direct) and max-pooling
- [ ] Stream weights from DDR once they no longer fit in BRAM
- [ ] Move to a small CIFAR-10 CNN
- [ ] Try camera or file input for a live demo

**Done when:** a CNN runs on the same flow.

---

## Chip budget (XC7Z020)

Check every HLS report against these limits. The MLP above uses about 107 KB of BRAM for weights.

| Resource | Amount | Note |
|---|---|---|
| DSP48 slices | 220 | One int8 MAC each, or two packed. A float multiply-add uses about 5. |
| BRAM36 blocks | 140 | About 630 KB on-chip |
| LUTs | 53k | |
| Flip-flops | 106k | |
| Clock | 100 MHz | Your current HLS clock (10 ns) |

## References

- [hls4ml](https://github.com/fastmachinelearning/hls4ml): turns small MLPs into Vitis HLS code. Its dense-layer code is a good comparison for your step 5 kernel.
- [FINN](https://github.com/Xilinx/finn): AMD's open flow from quantized PyTorch (Brevitas) to FPGA dataflow designs. It has MNIST MLP examples and supports PYNQ-Z1/Z2 boards, which use the 7020.
- [Brevitas](https://github.com/Xilinx/brevitas): PyTorch library for quantization-aware training (step 2).
- **Vitis AI / DPU:** AMD's main toolchain, but current versions target Zynq UltraScale+ and newer devices, not the 7020. That's why building your own HLS path is the practical way to go on this board.

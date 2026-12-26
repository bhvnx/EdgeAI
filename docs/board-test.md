# Testing the MNIST MLP on a Zybo Z7-20

This runs a small neural network (an MNIST digit classifier) on the Zybo Z7-20's FPGA fabric, plus the same network on its ARM core for comparison. You don't need to change any code. Build one app, load it over USB, and send back what the serial port prints.

It takes about 15 minutes, most of it the one-time app build.

## What you need

- A **Digilent Zybo Z7-20** (the -20, not the -10) and a micro-USB cable.
- A Windows PC with **AMD Vitis 2026.2** installed (it includes `xsdb`, used to load the board). Vivado is not needed: the hardware design is already built and in the repo.
- A serial terminal: PuTTY, Tera Term, or the VS Code "Serial Monitor" extension.
- This repo (branch `main`). If you already have it, run `git pull` to get the latest version:
  ```
  git clone https://github.com/bhvnx/EdgeAI.git
  cd EdgeAI
  ```

## 1. Build the app (once)

From the repo root, in a normal Command Prompt or PowerShell:
```
C:\AMDDesignTools\2026.2\Vitis\bin\vitis.bat -s sw/build_mlp_app.py
```
Use the path of your own Vitis install if it's elsewhere. This takes about 5 minutes. It's done when the last lines include:
```
PLATFORM_BUILD_RC 0 SUCCESS True
APP_BUILD_RC 0 ELF .../sw/ws/mlp_app/build/mlp_app.elf
```
If it fails with **"The workspace ... is already in use"**, a Vitis server from an earlier run is still alive. In Task Manager, end the `java.exe` that belongs to Vitis, then run the command again.

## 2. Set up the board

1. Set the boot-mode jumper **JP5 to JTAG**.
2. Set the power jumper **JP6 to USB** (or to WALL if you use a 5 V adapter).
3. Connect the micro-USB cable to the **PROG/UART** port (J12) and switch the board on (SW4).
4. In Device Manager → Ports (COM & LPT), note the COM port that appears for the board.
5. Open your serial terminal on that COM port at **115200 baud, 8 data bits, no parity, 1 stop bit**. Leave it open.

## 3. Run it

From the repo root:
```
C:\AMDDesignTools\2026.2\Vitis\bin\xsdb.bat sw/run_on_board.tcl
```
The script lists the JTAG targets, loads the FPGA bitstream, sets up the ARM's memory, then loads and starts the app. Results appear in the **serial terminal**, not in the xsdb window, within about a second.

## 4. What you should see

The serial terminal should show this, with real numbers in place of the `<...>`:
```
=== MNIST int8 MLP on Zybo Z7-20 ===

1. ARM Cortex-A9, C++ reference
  10 of 10 images match, <n> us per image

2. FPGA kernel, all 10 images in one start
  image 0 (label 7): FPGA says 7, expected 7  ok
  ...
  image 9 (label 8): FPGA says 8, expected 8  ok
  image 0 (label 7): FPGA says 7, expected 7  ok
  ...  (the same 10 lines again, from the one-image-per-start run)

3. Timing (ARM at 667 MHz, FPGA kernel at 100 MHz)
  ARM reference:           <n> us per image
  FPGA, 1 image per start: <n> us per image
  FPGA, batch of 10:       <n> us per image
  speedup over ARM (batch): <n>x

PASS: ARM and FPGA match the integer model bit for bit
```
The test passes if the last line says **PASS**. Please copy **the whole serial output** and send it back, whether it passed or failed.

## If something goes wrong

| What you see | Likely cause and fix |
|---|---|
| xsdb: no targets listed, or "no targets found" | The cable driver isn't installed, or JP5 isn't on JTAG. Run `C:\AMDDesignTools\2026.2\data\xicom\cable_drivers\nt64\install_drivers_wrapper.bat` as administrator, replug the board, and try again. |
| xsdb: "missing ... run sw/build_mlp_app.py first" | Step 1 didn't finish. Rerun it and check for `APP_BUILD_RC 0`. |
| Serial terminal shows nothing | Wrong COM port or baud rate, or the terminal was opened after the app ran. Fix the terminal, then run step 3 again. |
| Serial terminal shows garbage characters | The baud rate isn't 115200. |
| Output stops after "2. FPGA kernel..." | The kernel never reported done. Power-cycle the board and run step 3 again. If it repeats, send the output; it means the bitstream or the kernel connection is wrong. |
| Lines say MISMATCH, or the last line says FAIL | Send the full output. It is a real result, not a setup problem. |

Please also note your Vitis version and anything that differed from these steps.

# Step 8: load the bitstream and the MLP app onto a Zybo Z7-20 over JTAG and run it.
#
# 1. Set the Zybo's boot jumper JP5 to JTAG, connect the PROG/UART micro-USB port, power on.
# 2. Open a serial terminal on the board's COM port at 115200 baud, 8N1
#    (PuTTY, Tera Term, or the VS Code Serial Monitor).
# 3. From the repo root:
#      xsdb sw/run_on_board.tcl
#    (xsdb is in C:/AMDDesignTools/2026.2/Vitis/bin, as xsdb.bat)
#
# The app's results print on the serial terminal.

set root [file normalize [file dirname [info script]]/..]
set hw   $root/sw/ws/mlp_platform/export/mlp_platform/hw/sdt
set elf  $root/sw/ws/mlp_app/build/mlp_app.elf

foreach f [list $hw/mlp_zybo.bit $hw/ps7_init.tcl $elf] {
    if {![file exists $f]} { error "missing $f: run sw/build_mlp_app.py first" }
}

connect
puts "JTAG targets:"
puts [targets]

# Reset the whole system, then program the FPGA fabric.
targets -set -nocase -filter {name =~ "APU*"}
rst -system
after 1000
targets -set -nocase -filter {name =~ "xc7z020*"}
fpga -file $hw/mlp_zybo.bit

# Initialise the processing system (DDR, clocks, MIO) the way the FSBL would.
targets -set -nocase -filter {name =~ "APU*"}
source $hw/ps7_init.tcl
ps7_init
ps7_post_config

# Load and run the app on ARM core 0.
targets -set -nocase -filter {name =~ "*A9*#0"}
rst -processor
dow $elf
con
puts "App running: watch the serial terminal (115200 baud)."
after 5000
disconnect

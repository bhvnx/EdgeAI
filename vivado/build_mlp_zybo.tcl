# Step 7 of the roadmap: block design, bitstream and .xsa for the MLP kernel
# on a Digilent Zybo Z7-20.
#
# Run from the repo root (takes roughly 10-20 minutes):
#   vivado -mode batch -source vivado/build_mlp_zybo.tcl
#
# Before running:
#   1. Package the HLS kernel as IP (vitis-hls/mlp_component):
#        vitis-run --mode hls --package --config hls_config.cfg --work_dir mlp_component
#   2. Zybo Z7-20 board files must be installed (Vivado: Tools > Vivado Store > Boards,
#      or xhub::install [xhub::get_xitems *zybo-z7-20*]).
#
# Block design:
#   ARM (PS7) --M_AXI_GP0--> mlp s_axi_control   control registers, start/done
#   mlp m_axi_gmem0 (images) --+
#   mlp m_axi_gmem1 (scores, --+--> PS7 S_AXI_HP0 --> DDR
#                    digits)
#   mlp interrupt --> PS7 IRQ_F2P
#   FCLK_CLK0 = 100 MHz drives everything (the HLS target clock).
#
# Output: vivado/out/mlp_zybo.xsa (hardware + bitstream) for the Vitis app in step 8.

set root     [file normalize [file dirname [info script]]/..]
set proj_dir $root/vivado/mlp_zybo
set out_dir  $root/vivado/out
set ip_repo  $root/vitis-hls/mlp_component/mlp_component/hls/impl/ip
set jobs     4

if {![file exists $ip_repo/component.xml]} {
    error "HLS IP not found in $ip_repo. Package it first (see the top of this script)."
}

set board [lindex [lsort [get_board_parts -quiet digilentinc.com:zybo-z7-20:*]] end]
if {$board eq ""} {
    # Board files installed from the Vivado Store are not always on the search
    # path in batch mode: add the installed copies and look again.
    set paths [get_param board.repoPaths]
    foreach item [xhub::get_xitems -quiet *zybo-z7-20*] {
        if {[get_property IS_INSTALLED $item]} {
            lappend paths [get_property LOCAL_ROOT_DIR $item]
        }
    }
    set_param board.repoPaths $paths
    set board [lindex [lsort [get_board_parts -quiet digilentinc.com:zybo-z7-20:*]] end]
}
if {$board eq ""} {
    error "Zybo Z7-20 board files are not installed (see the top of this script)."
}
puts "Using board $board"

# ---- Project ---------------------------------------------------------------
create_project mlp_zybo $proj_dir -part xc7z020clg400-1 -force
set_property board_part $board [current_project]
set_property ip_repo_paths $ip_repo [current_project]
update_ip_catalog

# ---- Block design ------------------------------------------------------------
create_bd_design system

# Zynq processing system with the Zybo Z7-20 preset (DDR, MIO, clocks, UART).
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 ps7]
apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 \
    -config {make_external "FIXED_IO, DDR" apply_board_preset "1" Master "Disable" Slave "Disable"} $ps

set_property -dict [list \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ {100} \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
    CONFIG.PCW_USE_FABRIC_INTERRUPT {1} \
    CONFIG.PCW_IRQ_F2P_INTR {1} \
] $ps

# The MLP kernel from Vitis HLS.
set mlp [create_bd_cell -type ip -vlnv edgeai:hls:mlp:1.0 mlp_0]

# Control: ARM -> kernel registers.
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {/ps7/FCLK_CLK0 (100 MHz)} Clk_slave {Auto} Clk_xbar {Auto} \
             Master {/ps7/M_AXI_GP0} Slave {/mlp_0/s_axi_control} intc_ip {New AXI Interconnect} master_apm {0}} \
    [get_bd_intf_pins mlp_0/s_axi_control]

# Data: kernel -> DDR through the high-performance port HP0.
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {/ps7/FCLK_CLK0 (100 MHz)} Clk_xbar {Auto} \
             Master {/mlp_0/m_axi_gmem0} Slave {/ps7/S_AXI_HP0} intc_ip {New AXI Interconnect} master_apm {0}} \
    [get_bd_intf_pins ps7/S_AXI_HP0]
apply_bd_automation -rule xilinx.com:bd_rule:axi4 \
    -config {Clk_master {Auto} Clk_slave {/ps7/FCLK_CLK0 (100 MHz)} Clk_xbar {Auto} \
             Master {/mlp_0/m_axi_gmem1} Slave {/ps7/S_AXI_HP0} intc_ip {/axi_mem_intercon} master_apm {0}} \
    [get_bd_intf_pins mlp_0/m_axi_gmem1]

# "Done" interrupt to the ARM (optional for polling, ready for later).
connect_bd_net [get_bd_pins mlp_0/interrupt] [get_bd_pins ps7/IRQ_F2P]

assign_bd_address
validate_bd_design
save_bd_design

# ---- Build -------------------------------------------------------------------
set bd_file [get_files system.bd]
generate_target all $bd_file
set wrapper [make_wrapper -files $bd_file -top]
add_files -norecurse $wrapper
set_property top system_wrapper [current_fileset]
update_compile_order -fileset sources_1

launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    error "Implementation failed; see $proj_dir/mlp_zybo.runs/impl_1/runme.log"
}

# ---- Reports and hardware export ----------------------------------------------
file mkdir $out_dir
open_run impl_1
report_timing_summary -file $out_dir/timing_summary.rpt
report_utilization    -file $out_dir/utilization.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -hold]]

write_hw_platform -fixed -include_bit -force $out_dir/mlp_zybo.xsa

# Address map, for the ARM app.
set fp [open $out_dir/address_map.txt w]
foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps7/Data]] {
    set line [format "%-40s 0x%08X  range 0x%X" [get_property NAME $seg] \
        [get_property OFFSET $seg] [get_property RANGE $seg]]
    puts $fp $line
    puts "ADDR $line"
}
close $fp

puts "RESULT WNS=$wns WHS=$whs"
puts "RESULT xsa=$out_dir/mlp_zybo.xsa"

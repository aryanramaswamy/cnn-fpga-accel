#!/usr/bin/env bash
# Compiles and runs the hello-world UVM test with Vivado's simulator (xsim).
# Run from the repo root:   ./scripts/run_uvm_smoke.sh
# Vivado must be on your PATH first (source its settings64.sh).
set -e

if ! command -v xvlog >/dev/null 2>&1; then
  echo "ERROR: xvlog not found. Run: source <your Vivado install>/settings64.sh"
  exit 1
fi

mkdir -p build/uvm_smoke
cd build/uvm_smoke

# 1) Compile (xvlog). -sv = SystemVerilog, -L uvm = use the UVM library
xvlog -sv -L uvm ../../tb/uvm/smoke/hello_uvm.sv

# 2) Elaborate (xelab): link everything into one simulation snapshot
xelab tb_top -L uvm -s hello_sim -timescale 1ns/1ps

# 3) Simulate (xsim): -R = run to the end, then quit
xsim hello_sim -R

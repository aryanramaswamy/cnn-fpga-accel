#!/usr/bin/env bash
# Linux version of run_uvm.bat. Usage: ./scripts/run_uvm.sh <test> [images] [seed]
set -e
TEST="${1:-mnist_test}"; N="$2"; SEED="${3:-1}"; ROOT="$(pwd)"
FILES=$(sed "s|^|$ROOT/|" tb/uvm/uvm_files.f | tr '\n' ' ')
NARG=""; [ -n "$N" ] && NARG="-testplusarg N=$N"
mkdir -p build/uvm/sim && cd build/uvm/sim
xvlog -sv -L uvm $FILES
xelab tb_top -L uvm -s uvm_sim -timescale 1ns/1ps -mt off
xsim uvm_sim -R -sv_seed "$SEED" -testplusarg "UVM_TESTNAME=$TEST" -testplusarg UVM_NO_RELNOTES $NARG

#!/usr/bin/env bash
# Linux version of run_unit.bat. Usage: ./scripts/run_unit.sh tb_mac_requant [xsim|iverilog]
set -e
TB="$1"; SIM="${2:-xsim}"; ROOT="$(pwd)"
[ -f "tb/unit/$TB.f" ] || { echo "tb/unit/$TB.f not found (run from repo root)"; exit 1; }
FILES=$(sed "s|^|$ROOT/|" "tb/unit/$TB.f" | tr '\n' ' ')
VEC="$ROOT/mem/unit/${TB#tb_}_vectors.txt"
mkdir -p "build/unit/$TB" && cd "build/unit/$TB"
if [ "$SIM" = iverilog ]; then
  iverilog -g2012 -o "$TB.vvp" $FILES && vvp -n "$TB.vvp" +VEC="$VEC"
else
  xvlog -sv $FILES && xelab "$TB" -s "${TB}_sim" -timescale 1ns/1ps && xsim "${TB}_sim" -R -testplusarg VEC="$VEC"
fi

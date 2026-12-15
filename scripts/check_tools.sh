#!/usr/bin/env bash
# Prints which tools are installed and their versions.
# Run from the repo root:   ./scripts/check_tools.sh

check() {
  local name="$1"; shift
  if command -v "$name" >/dev/null 2>&1; then
    printf "  [OK]      %-10s %s\n" "$name" "$("$@" 2>&1 | head -n 1)"
  else
    printf "  [MISSING] %-10s\n" "$name"
  fi
}

echo "Tool check:"
check git       git --version
check python3   python3 --version
check verilator verilator --version
check iverilog  iverilog -V
check vivado    vivado -version
check xvlog     xvlog --version

echo
echo "Python packages (run inside your venv):"
python3 - <<'EOF'
import importlib
for pkg in ["numpy", "torch", "torchvision", "matplotlib", "serial", "PIL"]:
    try:
        m = importlib.import_module(pkg)
        print(f"  [OK]      {pkg:12s} {getattr(m, '__version__', '')}")
    except ImportError:
        print(f"  [MISSING] {pkg}")
EOF

@echo off
REM Compiles and runs the hello-world UVM test with Vivado's simulator (xsim).
REM Run from the repo root:   scripts\run_uvm_smoke.bat
REM Vivado's bin folder must be on your PATH (see README, Windows setup).

where xvlog >nul 2>nul
if errorlevel 1 (
  echo ERROR: xvlog not found. Add your Vivado bin folder to PATH, e.g.
  echo        C:\AMDDesignTools\2025.2\Vivado\bin   or   C:\Xilinx\Vivado\2025.2\bin
  exit /b 1
)

if not exist build\uvm_smoke mkdir build\uvm_smoke
pushd build\uvm_smoke

REM xvlog/xelab/xsim are .bat files on Windows, so they need "call"
REM or this script would stop after the first one.

REM 1) Compile: -sv = SystemVerilog, -L uvm = use the UVM library
call xvlog -sv -L uvm ..\..\tb\uvm\smoke\hello_uvm.sv || goto :fail

REM 2) Elaborate: link everything into one simulation snapshot
call xelab tb_top -L uvm -s hello_sim -timescale 1ns/1ps || goto :fail

REM 3) Simulate: -R = run to the end, then quit
call xsim hello_sim -R || goto :fail

popd
exit /b 0

:fail
popd
echo *** UVM smoke test FAILED - see messages above ***
exit /b 1

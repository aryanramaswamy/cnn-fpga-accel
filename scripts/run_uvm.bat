@echo off
REM Runs the UVM testbench in xsim.
REM Usage (from the repo root):
REM    scripts\run_uvm.bat <test> [images] [seed]
REM    scripts\run_uvm.bat mnist_test 100 1
REM    scripts\run_uvm.bat random_test 30 7
REM Tests: mnist_test, random_test, full_test
setlocal enabledelayedexpansion

set TEST=%~1
if "%TEST%"=="" set TEST=mnist_test
set N=%~2
set SEED=%~3
if "%SEED%"=="" set SEED=1
set ROOT=%CD%
if not exist "%ROOT%\tb\uvm\uvm_files.f" (
  echo ERROR: run this from the repo root.
  exit /b 1
)

set FILES=
for /f "usebackq delims=" %%L in ("%ROOT%\tb\uvm\uvm_files.f") do (
  set "LINE=%%L"
  set "LINE=!LINE:/=\!"
  set FILES=!FILES! "%ROOT%\!LINE!"
)

REM Quotes around "NAME=value" matter: Windows treats = as an argument separator.
set NARG=
if not "%N%"=="" set NARG=-testplusarg "N=%N%"

REM Run 3 folders below the repo root (like the unit tests), so the
REM "../../../mem/..." paths in the testbench point at the repo's mem folder.
if not exist build\uvm\sim mkdir build\uvm\sim
pushd build\uvm\sim

call xvlog -sv -L uvm %FILES% || goto :fail
REM -mt off: single-threaded code generation (avoids an xelab crash seen with UVM)
call xelab tb_top -L uvm -s uvm_sim -timescale 1ns/1ps -mt off || goto :fail
call xsim uvm_sim -R -sv_seed %SEED% -testplusarg "UVM_TESTNAME=%TEST%" -testplusarg UVM_NO_RELNOTES %NARG% || goto :fail

popd
exit /b 0

:fail
popd
echo *** UVM run FAILED to build or run - see messages above ***
exit /b 1

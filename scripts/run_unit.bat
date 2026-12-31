@echo off
REM Runs one unit testbench in Vivado's simulator (xsim).
REM Usage (from the repo root):   scripts\run_unit.bat tb_mac_requant
REM Optional 2nd argument = one extra plusarg, IN QUOTES:  scripts\run_unit.bat tb_cnn_top "N=5"
REM The file list is tb\unit\<name>.f  (one source file per line, paths from repo root)
REM Test vectors are passed as +VEC=<repo>\mem\unit\<name minus "tb_">_vectors.txt
setlocal enabledelayedexpansion

if "%~1"=="" (
  echo Usage: scripts\run_unit.bat ^<testbench name^>     e.g. tb_mac_requant
  exit /b 1
)
set TB=%~1
set ROOT=%CD%
if not exist "%ROOT%\tb\unit\%TB%.f" (
  echo ERROR: %ROOT%\tb\unit\%TB%.f not found. Run this from the repo root.
  exit /b 1
)

REM Build the list of source files as absolute paths
set FILES=
for /f "usebackq delims=" %%L in ("%ROOT%\tb\unit\%TB%.f") do (
  set "LINE=%%L"
  set "LINE=!LINE:/=\!"
  set FILES=!FILES! "%ROOT%\!LINE!"
)

REM Vector file: tb_mac_requant -> mem/unit/mac_requant_vectors.txt (forward slashes for SV).
REM The quotes around "VEC=..." matter: Windows treats = as a separator between .bat arguments.
set NAME=%TB:tb_=%
set VEC=%ROOT:\=/%/mem/unit/%NAME%_vectors.txt

if not exist build\unit\%TB% mkdir build\unit\%TB%
pushd build\unit\%TB%

call xvlog -sv %FILES% || goto :fail
call xelab %TB% -s %TB%_sim -timescale 1ns/1ps || goto :fail
set EXTRA=
if not "%~2"=="" set EXTRA=-testplusarg "%~2"
call xsim %TB%_sim -R -testplusarg "VEC=%VEC%" %EXTRA% || goto :fail

popd
exit /b 0

:fail
popd
echo *** %TB% FAILED to build or run - see messages above ***
exit /b 1

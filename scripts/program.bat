@echo off
REM Loads the bitstream onto the plugged-in Nexys A7 over USB.
REM Run from the repo root:   scripts\program.bat
if not exist build\vivado mkdir build\vivado
call vivado -mode batch -nojournal -log build\vivado\program.log -source scripts\program.tcl

@echo off
REM Builds the bitstream (synthesis + implementation + reports). Takes ~5-15 minutes.
REM Run from the repo root:   scripts\build.bat
if not exist build\vivado mkdir build\vivado
call vivado -mode batch -nojournal -log build\vivado\build.log -source scripts\build.tcl

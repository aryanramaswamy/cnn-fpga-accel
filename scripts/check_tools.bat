@echo off
REM Prints which tools are installed. Run from the repo root:   scripts\check_tools.bat
REM Activate your venv first (.venv\Scripts\activate) so the Python check is accurate.

echo Tool check:
for %%T in (git python xvlog xelab xsim vivado) do (
  where %%T >nul 2>nul && (echo   [OK]      %%T) || (echo   [MISSING] %%T)
)

echo.
echo Versions:
git --version 2>nul
python --version 2>nul
call xvlog --version 2>nul | findstr /i "vivado xvlog"

echo.
echo Python packages:
python -c "import importlib.util as u;[print(('  [OK]      ' if u.find_spec(p) else '  [MISSING] ')+p) for p in ['numpy','torch','torchvision','matplotlib','serial','PIL']]"

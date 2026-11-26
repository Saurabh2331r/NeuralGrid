@echo off
setlocal
cd /d "%~dp0"
echo NeuralGrid - Delhi Electricity Demand Forecasting
py -3.12 -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>&1
if not errorlevel 1 goto use_launcher
python -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>&1
if not errorlevel 1 goto use_python
echo Python 3.12 was not found. Install 64-bit Python 3.12 with the Python launcher.
echo Then run this file again.
pause
exit /b 1
:use_launcher
py -3.12 "utils\launch.py"
goto finished
:use_python
python "utils\launch.py"
:finished
if errorlevel 1 (
 echo Setup or launch failed. Read the error above, correct it, and run again.
 pause
 exit /b 1
)
endlocal

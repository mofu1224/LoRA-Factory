@echo off
setlocal EnableExtensions
rem LoRA Factory launcher for a source checkout.
rem   (no arguments)  Double-click: prepare the environment on first run, then start the GUI.
rem   --setup         Only prepare the environment (pinned uv, Python 3.12, dependencies).
rem   --gui           Start the GUI without waiting for a key on errors.
rem   --console       Run the GUI in this console so errors stay visible.
rem   anything else   Run the lora-factory command line, e.g. "LoRA-Factory.cmd doctor".
rem With arguments the exit code is returned and the script never waits for input.

set "LF_ROOT=%~dp0"
set "LF_PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
set "LF_SCRIPT=%LF_ROOT%scripts\launch.ps1"
rem Let Windows PowerShell use its own modules even when started from PowerShell 7.
set "PSModulePath="

if "%~1"=="" goto interactive
if /i "%~1"=="--setup" goto setup
if /i "%~1"=="--gui" goto gui
if /i "%~1"=="--console" goto console

"%LF_PS%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%LF_SCRIPT%" -Mode Setup -Quiet
if errorlevel 1 exit /b %ERRORLEVEL%
"%LF_ROOT%.venv\Scripts\lora-factory.exe" %*
exit /b %ERRORLEVEL%

:setup
"%LF_PS%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%LF_SCRIPT%" -Mode Setup
exit /b %ERRORLEVEL%

:gui
"%LF_PS%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%LF_SCRIPT%" -Mode Gui
exit /b %ERRORLEVEL%

:console
"%LF_PS%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%LF_SCRIPT%" -Mode Setup
if errorlevel 1 exit /b %ERRORLEVEL%
"%LF_ROOT%.venv\Scripts\python.exe" -m lora_factory
exit /b %ERRORLEVEL%

:interactive
"%LF_PS%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%LF_SCRIPT%" -Mode Gui
if errorlevel 1 goto failed
exit /b 0

:failed
set "LF_EXIT=%ERRORLEVEL%"
echo.
echo LoRA Factory could not start (exit code %LF_EXIT%).
echo Fix the problem shown above, then start LoRA-Factory.cmd again.
pause
exit /b %LF_EXIT%

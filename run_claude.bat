@echo off
rem Double-click to run the job Claude has queued and send its output back.
rem The logic lives in remote/runner.py, fetched fresh every time.
setlocal EnableExtensions
title RocketPreTrain - Claude job
set "BRANCH=claude/project-thread-5ftm7g"
cd /d "%~dp0"

if not exist "main.py" goto wrongfolder
where git >nul 2>nul
if errorlevel 1 goto nogit
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" goto nopython

echo Getting the latest job...
git fetch --quiet origin "+refs/heads/%BRANCH%:refs/claude/code"
if errorlevel 1 goto nofetch
if not exist ".claude-runner" mkdir ".claude-runner"
git show refs/claude/code:remote/runner.py > ".claude-runner\runner.py"
if errorlevel 1 goto nofetch
"%PY%" -u ".claude-runner\runner.py"
goto end

:wrongfolder
echo PROBLEM: this file must sit in the RocketPreTrain folder, next to main.py.
goto end
:nogit
echo PROBLEM: git was not found on this PC.
goto end
:nopython
echo PROBLEM: no .venv was found in this folder or the one above it.
goto end
:nofetch
echo PROBLEM: could not get the job from GitHub. Check the internet connection and the message above.
:end
echo.
pause

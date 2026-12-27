@echo off
setlocal
chcp 65001 >nul 2>&1
title Inkling-2-Mini-Base RTX 3050 6GB Turbo
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\one_click_run.ps1" %*
set ERR=%ERRORLEVEL%
if not "%ERR%"=="0" (
    echo.
    echo [ERROR] Exited with code %ERR%. See message above.
    pause
)
exit /b %ERR%

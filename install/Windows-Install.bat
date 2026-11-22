@echo off
rem Double-click to install Nodatacentersjustfriends on this PC.
title Nodatacentersjustfriends installer
cd /d "%~dp0.."
where py >/dev/null 2>/dev/null
if %errorlevel%==0 (
    py -3 install\install.py --worker %*
) else (
    python install\install.py --worker %*
)
pause

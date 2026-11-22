@echo off
rem Opens the crew page in Chrome with tab throttling off, so a covered or unfocused
rem window keeps full power (11-22: an hour-long load stall on this PC).
rem Same Chrome profile on purpose: the saved model layers stay on this PC.
tasklist /FI "IMAGENAME eq chrome.exe" 2>NUL | find /I "chrome.exe" >NUL
if not errorlevel 1 (
  echo Chrome is already open. The power settings only apply to a fresh start.
  echo Close every Chrome window ^(and check the tray icon^), then run this again.
  pause
  exit /b
)
set CHROME=%ProgramFiles%\Google\Chrome\Application\chrome.exe
if not exist "%CHROME%" set CHROME=%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe
if not exist "%CHROME%" set CHROME=%LocalAppData%\Google\Chrome\Application\chrome.exe
start "" "%CHROME%" --disable-backgrounding-occluded-windows --disable-renderer-backgrounding --disable-background-timer-throttling https://192.168.0.147:8800/

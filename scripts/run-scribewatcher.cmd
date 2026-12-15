@echo off
rem ScribeWatcher launcher for Task Scheduler. Keeps the app up: if it
rem crashes, waits 10s and relaunches. Logs append to data\service.log.
cd /d "%~dp0.."

rem Another instance already owns the port: leave it alone.
netstat -ano | findstr ":8765" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 exit /b 0

if not exist data mkdir data

:loop
echo [%date% %time%] launcher: starting scribewatcher >> data\service.log
".venv\Scripts\python.exe" -m scribewatcher >> data\service.log 2>&1
echo [%date% %time%] launcher: scribewatcher exited (code %errorlevel%), restarting in 10s >> data\service.log
timeout /t 10 /nobreak >nul
goto loop

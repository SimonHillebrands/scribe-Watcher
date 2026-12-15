@echo off
rem ScribeWatcher launcher for Task Scheduler. Keeps the app up: if it
rem crashes, waits 10s and relaunches. Logs append to data\service.log.
cd /d "%~dp0.."

rem Another instance already owns the port: leave it alone.
netstat -ano | findstr ":8765" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 exit /b 0

if not exist data mkdir data

rem Rotate service.log if it exceeds ~5 MB so unattended logs stay bounded
if exist data\service.log (
    for %%A in (data\service.log) do if %%~zA GTR 5242880 (
        move /y data\service.log data\service.log.1 >nul 2>&1
    )
)

:loop
echo [%date% %time%] launcher: starting scribewatcher >> data\service.log
".venv\Scripts\python.exe" -m scribewatcher >> data\service.log 2>&1
echo [%date% %time%] launcher: scribewatcher exited (code %errorlevel%), restarting in 10s >> data\service.log
rem Note: timeout /t fails under hidden wscript/Task Scheduler (no console stdin);
rem ping loopback sleeps reliably for 10 seconds with zero console dependency.
ping -n 11 127.0.0.1 >nul
goto loop

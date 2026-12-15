@echo off
rem Supervisor launcher for Task Scheduler. The supervisor owns ScribeWatcher
rem (see supervisor\supervisor.toml); this loop only keeps the supervisor
rem itself up. It runs on system Python 3.12, never the app's venv.
rem SUPERVISOR_TOKEN / SUPERVISOR_HOST / SUPERVISOR_PORT come from the
rem environment (set them as user environment variables).
rem Supervisor output appends to data\supervisor.log; app output goes to
rem data\service.log as before.
cd /d "%~dp0.."

rem Another supervisor already owns the port: leave it alone.
netstat -ano | findstr ":8766" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 exit /b 0

if not exist data mkdir data

:loop
rem Rotate supervisor.log past ~5 MB so unattended logs stay bounded
if exist data\supervisor.log (
    for %%A in (data\supervisor.log) do if %%~zA GTR 5242880 (
        move /y data\supervisor.log data\supervisor.log.1 >nul 2>&1
    )
)
echo [%date% %time%] launcher: starting supervisor >> data\supervisor.log
py -3.12 supervisor\run.py >> data\supervisor.log 2>&1
echo [%date% %time%] launcher: supervisor exited (code %errorlevel%), restarting in 10s >> data\supervisor.log
rem Note: timeout /t fails under hidden wscript/Task Scheduler (no console stdin);
rem ping loopback sleeps reliably for 10 seconds with zero console dependency.
ping -n 11 127.0.0.1 >nul
goto loop

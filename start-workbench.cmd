@echo off
setlocal
cd /d "%~dp0"
if exist ".demo-venv\Scripts\python.exe" goto check
where uv >nul 2>&1
if not errorlevel 1 goto uv
if exist "%USERPROFILE%\.local\bin\uv.exe" goto uv_local
where py >nul 2>&1
if errorlevel 1 goto python
py -3.12 -m venv .demo-venv
if errorlevel 1 goto python
goto check
:python
python -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>&1
if errorlevel 1 goto missing
python -m venv .demo-venv
if errorlevel 1 goto failed
goto check
:uv_local
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
:uv
uv venv --python 3.12 --seed .demo-venv
if errorlevel 1 goto failed
:check
set "EXE=.demo-venv\Scripts\python.exe"
"%EXE%" -c "import fastapi, sqlalchemy, xgboost, pandas, yaml, joblib, uvicorn" >nul 2>&1
if not errorlevel 1 goto start
echo First setup: installing packages. Internet is needed once.
"%EXE%" -m pip install -r requirements-demo.txt
if errorlevel 1 goto failed
:start
"%EXE%" -m fraud_detection.demo.run
if errorlevel 1 goto failed
exit /b 0
:missing
echo Install Microsoft Windows 64-bit Python 3.12 from python.org or uv from docs.astral.sh.
:failed
echo The demo could not start. Keep this window open to read the error above.
pause
exit /b 1
